"""Discourse router, measured by cross-validation on the hand-labelled set.

The labelled set has grown from 146 sentences to 409 across four lectures, so
the Phase 4 comparison is worth redoing properly and in one committed place
rather than from a scratch script.

Two things about this data shape the measurement, and both are properties of
lecture speech rather than of the labelling:

**The classes are extremely unbalanced.** 195 derivation and 172 explanation
against 5 exam_hint, 10 off_topic and 11 definition. Two people labelling 409
sentences moved exam_hint from 3 to 5, which is strong evidence that exam
hints are genuinely rare rather than under-labelled. Overall accuracy is
therefore close to meaningless here - a model that answers "derivation" to
everything scores 48% - so macro F1 is the headline, and per-class recall on
the rare classes is what actually matters, because those are the classes the
notes act on.

**The rare classes cap the number of folds.** A stratified split needs at
least one example of every class in every fold, so with 5 exam_hints the most
we can do is 5 folds, and each test fold then contains exactly one. A single
example decides that class's score in that fold, so its per-class numbers
carry error bars wide enough to be worth stating rather than quoting to one
decimal place.

Three systems are compared on identical folds: the TF-IDF + logistic
regression baseline, fine-tuned DistilBERT, and the rules-plus-model hybrid
the pipeline currently uses.

    python -m lecturelens.routers.cv_transcript_router --device cuda
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import logging
from pathlib import Path

from lecturelens.routers.transcript_router import LABELS

log = logging.getLogger(__name__)

SENTENCES = Path("data/labels/transcript_sentences.csv")
RESULTS = Path("evaluation/results/transcript_router_cv.json")


def load_sentences(path=SENTENCES) -> tuple[list[str], list[str]]:
    texts, labels = [], []
    with Path(path).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            text = (row.get("text") or "").strip()
            label = (row.get("label") or "").strip()
            if text and label in LABELS:
                texts.append(text)
                labels.append(label)
    return texts, labels


def usable_folds(labels: list[str], wanted: int) -> int:
    """Folds a stratified split can actually make.

    Capped by the rarest class: a fold cannot hold a class that has fewer
    examples than there are folds.
    """
    rarest = min(collections.Counter(labels).values())
    if rarest < wanted:
        log.warning("reducing to %d fold(s): the rarest class has %d example(s)",
                    rarest, rarest)
    return max(2, min(wanted, rarest))


# --------------------------------------------------------------- the systems

def run_tfidf(train_texts, train_labels, test_texts, **_):
    from lecturelens.routers.transcript_router import TfidfLogRegRouter

    router = TfidfLogRegRouter()
    router.fit(train_texts, train_labels)
    return [d.label for d in router.predict_batch(test_texts)]


def run_distilbert(train_texts, train_labels, test_texts, *, device="cpu",
                   epochs=4, seed=0, **_):
    """Fine-tune DistilBERT on this fold and predict its held-out sentences.

    `DistilBertRouter` is inference-only - it loads a fine-tuned directory and
    refuses to run on the base model, so that a pipeline cannot quietly route
    an entire lecture with an untrained classifier head. Training therefore
    lives in scripts/train_transcript_router.py, and this reuses that fold
    helper rather than keeping a second copy of the training loop that could
    drift away from the one that produces the shipped model.
    """
    import sys
    from pathlib import Path as _Path

    root = _Path(__file__).resolve().parent.parent.parent
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from scripts.train_transcript_router import _distilbert_fold

    return _distilbert_fold(
        list(zip(train_texts, train_labels)), test_texts,
        list(LABELS), epochs, seed, device,
    )


def run_hybrid(train_texts, train_labels, test_texts, *, device="cpu", **_):
    """Rules first, the fitted baseline underneath - what the pipeline runs."""
    from lecturelens.routers.transcript_router import (
        HybridRouter,
        TfidfLogRegRouter,
    )

    model = TfidfLogRegRouter()
    model.fit(train_texts, train_labels)
    router = HybridRouter(model=model)
    return [d.label for d in router.predict_batch(test_texts)]


SYSTEMS = {
    "tfidf_logreg": run_tfidf,
    "distilbert": run_distilbert,
    "hybrid_rules": run_hybrid,
}


def cross_validate(*, path=SENTENCES, folds: int = 5, systems=("tfidf_logreg",
                   "hybrid_rules", "distilbert"), device: str = "cpu",
                   epochs: int = 4, seed: int = 0) -> dict:
    from sklearn.metrics import classification_report, confusion_matrix
    from sklearn.model_selection import StratifiedKFold
    import numpy as np

    texts, labels = load_sentences(path)
    if not texts:
        raise SystemExit(f"no labelled sentences in {path}")
    counts = collections.Counter(labels)
    log.info("%d labelled sentences: %s", len(texts), dict(counts.most_common()))

    folds = usable_folds(labels, folds)
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    splits = list(splitter.split(texts, labels))

    truth: list[str] = []
    predictions: dict[str, list[str]] = {name: [] for name in systems}
    per_fold: dict[str, list[float]] = {name: [] for name in systems}

    for fold, (train_idx, test_idx) in enumerate(splits, 1):
        train_texts = [texts[i] for i in train_idx]
        train_labels = [labels[i] for i in train_idx]
        test_texts = [texts[i] for i in test_idx]
        test_labels = [labels[i] for i in test_idx]
        truth.extend(test_labels)

        for name in systems:
            predicted = SYSTEMS[name](
                train_texts, train_labels, test_texts,
                device=device, epochs=epochs, seed=seed + fold,
            )
            predictions[name].extend(predicted)
            hit = sum(a == b for a, b in zip(test_labels, predicted)) / len(test_labels)
            per_fold[name].append(round(hit, 4))
            log.info("fold %d/%d  %-14s accuracy %.1f%%",
                     fold, folds, name, hit * 100)

    present = sorted({*truth})
    result = {
        "sentences": len(texts),
        "folds": folds,
        "class_counts": dict(counts.most_common()),
        "labels": present,
        "systems": {},
    }
    for name in systems:
        report_dict = classification_report(
            truth, predictions[name], labels=present,
            output_dict=True, zero_division=0)
        result["systems"][name] = {
            "accuracy_mean": round(float(np.mean(per_fold[name])), 4),
            "accuracy_std": round(float(np.std(per_fold[name])), 4),
            "macro_f1": round(report_dict["macro avg"]["f1-score"], 4),
            "per_fold": per_fold[name],
            "report": report_dict,
            "confusion": confusion_matrix(
                truth, predictions[name], labels=present).tolist(),
        }
    return result


def report(result: dict) -> str:
    names = list(result["systems"])
    width = max(len(n) for n in names) + 2
    lines = [
        f"Discourse router: {result['sentences']} hand-labelled sentences, "
        f"{result['folds']}-fold cross-validation",
        "",
        "class balance: " + ", ".join(
            f"{k} {v}" for k, v in result["class_counts"].items()),
        "",
        f"{'system':{width}}{'accuracy':>11}{'macro F1':>11}{'std':>8}",
    ]
    for name in names:
        s = result["systems"][name]
        lines.append(
            f"{name:{width}}{s['accuracy_mean'] * 100:>10.1f}%"
            f"{s['macro_f1'] * 100:>10.1f}%{s['accuracy_std'] * 100:>8.1f}"
        )
    lines += ["", "per-class F1:",
              f"{'class':14}{'support':>9}" + "".join(f"{n[:12]:>14}" for n in names)]
    for label in result["labels"]:
        first = result["systems"][names[0]]["report"].get(label, {})
        row = f"{label:14}{int(first.get('support', 0)):>9}"
        for name in names:
            cell = result["systems"][name]["report"].get(label, {})
            row += f"{cell.get('f1-score', 0) * 100:>13.1f}%"
        lines.append(row)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", default=str(SENTENCES))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--skip-distilbert", action="store_true",
                        help="the slow one; leave it out for a quick pass")
    parser.add_argument("--out", default=str(RESULTS))
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(message)s",
                        datefmt="%H:%M:%S")

    systems = ["tfidf_logreg", "hybrid_rules"]
    if not args.skip_distilbert:
        systems.append("distilbert")

    result = cross_validate(path=args.labels, folds=args.folds,
                            systems=tuple(systems), device=args.device,
                            epochs=args.epochs)
    text = report(result)
    print("\n" + text + "\n")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    out.with_suffix(".txt").write_text(text + "\n", encoding="utf-8")
    print(f"written to {out} and {out.with_suffix('.txt')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
