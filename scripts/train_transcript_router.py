"""Train the transcript router: discourse classification over lecture speech.

    python scripts/train_transcript_router.py --weak-label      # bootstrap
    python scripts/train_transcript_router.py --train           # baseline
    python scripts/train_transcript_router.py --train --distilbert

The brief bootstraps labels with an LLM and has a human correct them. No API
key is configured, so the bootstrap comes from labelling functions instead
(nlp/weak_labels.py) - the data-programming approach. That is a substitute, not
a shortcut, and in two ways a better one for a project that has to be
reproducible: it costs nothing and runs offline, and a wrong label can be
traced to the rule that caused it, which an LLM's labels cannot.

The labels are noisy by construction. That is exactly why the classifier is
**evaluated against a hand-labelled gold set and never against the weak
labels** - otherwise the number measures how well the model imitated the rules,
which is not a question anyone cares about.

Two versions, so the fine-tuned model has something to beat:

- v1, TF-IDF + logistic regression. Interpretable - its coefficients read off
  as the cue phrases for each class - and hard to beat on a task where the
  classes really are signalled by phrases.
- v2, fine-tuned DistilBERT. Contextual, so it can catch a definition phrased
  without any of the usual cues.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lecturelens.config import load_config                              # noqa: E402
from lecturelens.evaluation.eval_routers import (                       # noqa: E402
    report as router_report,
    score_router,
)
from lecturelens.nlp.weak_labels import label_sentences                 # noqa: E402
from lecturelens.routers.transcript_router import (                     # noqa: E402
    LABELS,
    TfidfLogRegRouter,
)
from lecturelens.schema import Sentence                                 # noqa: E402

log = logging.getLogger("train_transcript_router")

WEAK_PATH = Path("data/labels/transcript_weak.csv")
GOLD_PATH = Path("data/labels/transcript_sentences.csv")
CHECKPOINT = Path("models/transcript_router.joblib")
BACKGROUND = "explanation"


# ------------------------------------------------------------------ the corpus

def lecture_of(video_id: str) -> str:
    """The lecture a cache directory belongs to, ignoring a variant suffix."""
    return video_id.split("-", 1)[0]


def load_corpus(cache_root: Path) -> list[dict]:
    """Every cleaned sentence, one transcript per lecture.

    A lecture can be cached more than once - `OgbBtDCNELA` from YouTube's own
    captions and `OgbBtDCNELA-whisper` from our transcription - and the two say
    the same sentences in almost the same words. Keeping both would put near
    duplicates on either side of the train/test split and inflate every number
    reported here, so one variant per lecture is kept: the plain id when it
    exists, otherwise the longest transcript.
    """
    by_lecture: dict[str, list[Path]] = {}
    for clean_file in sorted(cache_root.glob("*/clean.json")):
        by_lecture.setdefault(lecture_of(clean_file.parent.name), []).append(clean_file)

    chosen: list[Path] = []
    for lecture, files in sorted(by_lecture.items()):
        plain = [f for f in files if f.parent.name == lecture]
        pick = plain[0] if plain else max(
            files,
            key=lambda f: len(json.loads(f.read_text(encoding="utf-8"))
                              .get("sentences", [])),
        )
        if len(files) > 1:
            dropped = [f.parent.name for f in files if f is not pick]
            log.info("lecture %s: using %s, ignoring %s as a duplicate transcript",
                     lecture, pick.parent.name, ", ".join(dropped))
        chosen.append(pick)

    rows: list[dict] = []
    for clean_file in chosen:
        video_id = clean_file.parent.name
        data = json.loads(clean_file.read_text(encoding="utf-8"))
        for raw in data.get("sentences", []):
            sentence = Sentence.from_dict(raw)
            if not sentence.text.strip():
                continue
            rows.append({
                "video_id": video_id,
                "index": sentence.index,
                "start": sentence.start,
                "end": sentence.end,
                "text": sentence.text,
            })
    log.info("loaded %d sentence(s) from %d lecture(s)",
             len(rows), len({r['video_id'] for r in rows}))
    return rows


def write_weak_labels(rows: list[dict], path: Path = WEAK_PATH) -> Path:
    """Apply the labelling functions and save, for inspection and training."""
    sentences = [
        Sentence(text=r["text"], start=r["start"], end=r["end"], index=r["index"])
        for r in rows
    ]
    # No default. "No rule fired" is an absence of evidence, not evidence of
    # background: the rules only describe the five marked classes, so a
    # sentence with no cue could be any of them. Calling it `explanation`
    # turns silence into a confident wrong label, and because most of the
    # corpus is silent those labels dominate - trained that way the model
    # reached derivation recall 0.32 at precision 0.92, having learned to
    # answer `explanation` for the derivations the rules had missed.
    labelled = label_sentences(sentences, default=None)

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["video_id", "index", "weak_label", "agreement", "rules", "text"],
        )
        writer.writeheader()
        for row, weak in zip(rows, labelled):
            writer.writerow({
                "video_id": row["video_id"],
                "index": row["index"],
                "weak_label": weak["weak_label"],
                "agreement": weak["agreement"],
                "rules": " | ".join(weak["rules"]),
                "text": row["text"],
            })
    log.info("wrote %s", path)
    return path


def read_weak_labels(path: Path = WEAK_PATH) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_gold(path: Path = GOLD_PATH) -> dict[tuple[str, int], str]:
    """Hand labels keyed by (video_id, sentence index)."""
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as handle:
        return {
            (row["video_id"], int(row["index"])): row["label"]
            for row in csv.DictReader(handle)
            if row.get("label") in LABELS
        }


# ----------------------------------------------------------------- training

def split_gold(gold: dict[tuple[str, int], str], test_fraction: float, seed: int):
    """Stratified split of the hand labels into train and test halves.

    The hand labels cannot all be test data. The rule-flagged sentences are the
    only place the marked classes appear at any density, so putting every one
    of them in the test set leaves a training set that is pure background - the
    classifier then has one class to learn and the run fails outright, which is
    exactly what happened the first time.

    Stratifying matters for the same reason: with `exam_hint` appearing three
    times in the whole corpus, a random split can easily put all three on one
    side and leave the other unable to learn or to measure the class at all.
    """
    import random

    rng = random.Random(seed)
    by_label: dict[str, list] = {}
    for key, label in sorted(gold.items()):
        by_label.setdefault(label, []).append(key)

    train_keys, test_keys = set(), set()
    for label, keys in sorted(by_label.items()):
        rng.shuffle(keys)
        # At least one of each class on each side wherever the class allows it.
        cut = max(1, round(len(keys) * (1 - test_fraction))) if len(keys) > 1 else 1
        train_keys.update(keys[:cut])
        test_keys.update(keys[cut:])
    return train_keys, test_keys


def train(
    weak_path: Path = WEAK_PATH,
    gold_path: Path = GOLD_PATH,
    checkpoint: Path = CHECKPOINT,
    min_agreement: float = 0.6,
    test_fraction: float = 0.5,
    seed: int = 0,
    weak_only: bool = False,
) -> dict:
    """Fit the TF-IDF baseline and score it on held-out hand labels.

    Training data is the hand-labelled training half plus the rest of the
    corpus carrying weak labels - semi-supervised, because 146 hand labels
    alone are thin and 379 weak ones alone are noisy. `weak_only` drops the
    human half, which is the ablation that says whether the hand labels earned
    their cost.
    """
    rows = read_weak_labels(weak_path)
    gold = read_gold(gold_path)
    if not rows:
        raise SystemExit(f"no weak labels in {weak_path}; run --weak-label first")
    if not gold:
        raise SystemExit(
            f"no hand labels in {gold_path}. The model can only be measured "
            "against human labels, never against the rules that trained it."
        )

    train_keys, test_keys = split_gold(gold, test_fraction, seed)

    train_rows: list[dict] = []
    test_rows: list[dict] = []
    for row in rows:
        key = (row["video_id"], int(row["index"]))
        if key in test_keys:
            test_rows.append({**row, "gold": gold[key]})
        elif key in train_keys:
            if not weak_only:
                train_rows.append({**row, "label": gold[key], "source": "human"})
        elif row["weak_label"] and float(row["agreement"]) >= min_agreement:
            # Contested weak labels are dropped: a sentence three rules
            # disagreed about is a worse training example than no example.
            train_rows.append({**row, "label": row["weak_label"], "source": "weak"})

    if not test_rows:
        raise SystemExit("the gold sentences are not in the weak-label corpus")

    counts = Counter(row["label"] for row in train_rows)
    sources = Counter(row["source"] for row in train_rows)
    log.info("training on %d sentence(s) %s: %s",
             len(train_rows), dict(sources), dict(counts))
    log.info("testing on %d held-out hand-labelled sentence(s)", len(test_rows))

    router = TfidfLogRegRouter(min_confidence=0.4)
    router.fit([r["text"] for r in train_rows], [r["label"] for r in train_rows])

    truth = [r["gold"] for r in test_rows]
    predicted = [d.label for d in router.predict_batch([r["text"] for r in test_rows])]
    labels = sorted(set(truth) | set(predicted))
    score = score_router(
        truth, predicted, labels=labels,
        items=[{"index": int(r["index"]), "timestamp": None,
                "note": r["text"][:70]} for r in test_rows],
    )

    router.save(checkpoint)
    return {
        "router": router,
        "score": score,
        "train_size": len(train_rows),
        "test_size": len(test_rows),
        "train_counts": dict(counts),
        "train_sources": dict(sources),
        "gold_counts": dict(Counter(truth)),
    }


def train_distilbert(
    weak_path: Path = WEAK_PATH,
    gold_path: Path = GOLD_PATH,
    model_dir: Path = Path("models/transcript_router_distilbert"),
    base_model: str = "distilbert-base-uncased",
    epochs: int = 8,
    batch_size: int = 16,
    learning_rate: float = 3e-5,
    test_fraction: float = 0.5,
    seed: int = 0,
    device: str = "cpu",
) -> dict:
    """v2: fine-tune DistilBERT on the same split the baseline was scored on.

    Same sentences, same split, same held-out labels - otherwise "v2 is better"
    is a claim about the split rather than about the model.
    """
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    rows = read_weak_labels(weak_path)
    gold = read_gold(gold_path)
    if not gold:
        raise SystemExit(f"no hand labels in {gold_path}")

    train_keys, test_keys = split_gold(gold, test_fraction, seed)
    by_key = {(r["video_id"], int(r["index"])): r for r in rows}

    train_items = [(by_key[k]["text"], gold[k]) for k in sorted(train_keys) if k in by_key]
    test_items = [(by_key[k]["text"], gold[k]) for k in sorted(test_keys) if k in by_key]
    labels = sorted({label for _, label in train_items + test_items})
    index_of = {label: i for i, label in enumerate(labels)}

    torch.manual_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForSequenceClassification.from_pretrained(
        base_model, num_labels=len(labels),
        id2label={i: l for l, i in index_of.items()},
        label2id=index_of,
    ).to(device)

    def encode(items):
        texts = [t for t, _ in items]
        batch = tokenizer(texts, padding=True, truncation=True,
                          max_length=128, return_tensors="pt")
        batch["labels"] = torch.tensor([index_of[l] for _, l in items])
        return batch

    train_batch = encode(train_items)
    loader = DataLoader(
        list(range(len(train_items))), batch_size=batch_size, shuffle=True
    )
    optimiser = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    for epoch in range(epochs):
        model.train()
        total = 0.0
        for batch_ids in loader:
            inputs = {k: v[batch_ids].to(device) for k, v in train_batch.items()}
            optimiser.zero_grad()
            loss = model(**inputs).loss
            loss.backward()
            optimiser.step()
            total += float(loss.detach()) * len(batch_ids)
        log.info("epoch %d: loss %.4f", epoch, total / max(1, len(train_items)))

    model.eval()
    test_batch = encode(test_items)
    with torch.no_grad():
        logits = model(
            input_ids=test_batch["input_ids"].to(device),
            attention_mask=test_batch["attention_mask"].to(device),
        ).logits
    predicted = [labels[i] for i in logits.argmax(dim=-1).cpu().tolist()]
    truth = [label for _, label in test_items]

    model_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)
    log.info("saved distilbert to %s", model_dir)

    return {
        "score": score_router(truth, predicted, labels=labels),
        "train_size": len(train_items),
        "test_size": len(test_items),
        "model_dir": str(model_dir),
    }


def _distilbert_fold(train_items, test_texts, labels, epochs, seed, device):
    """Fine-tune one fold's DistilBERT and predict its held-out sentences."""
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    index_of = {label: i for i, label in enumerate(labels)}
    torch.manual_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    model = AutoModelForSequenceClassification.from_pretrained(
        "distilbert-base-uncased", num_labels=len(labels),
    ).to(device)

    usable = [(t, l) for t, l in train_items if l in index_of]
    batch = tokenizer([t for t, _ in usable], padding=True, truncation=True,
                      max_length=128, return_tensors="pt")
    batch["labels"] = torch.tensor([index_of[l] for _, l in usable])

    optimiser = torch.optim.AdamW(model.parameters(), lr=3e-5)
    loader = DataLoader(list(range(len(usable))), batch_size=16, shuffle=True)
    model.train()
    for _ in range(epochs):
        for ids in loader:
            inputs = {k: v[ids].to(device) for k, v in batch.items()}
            optimiser.zero_grad()
            model(**inputs).loss.backward()
            optimiser.step()

    model.eval()
    encoded = tokenizer(test_texts, padding=True, truncation=True,
                        max_length=128, return_tensors="pt")
    with torch.no_grad():
        logits = model(input_ids=encoded["input_ids"].to(device),
                       attention_mask=encoded["attention_mask"].to(device)).logits
    return [labels[i] for i in logits.argmax(dim=-1).cpu().tolist()]


def cross_validate(
    weak_path: Path = WEAK_PATH,
    gold_path: Path = GOLD_PATH,
    folds: int = 5,
    min_agreement: float = 0.6,
    seed: int = 0,
    model: str = "tfidf",
    epochs: int = 30,
    device: str = "cpu",
) -> dict:
    """Stratified k-fold over the hand labels, pooling predictions.

    A single split cannot measure this corpus. With 146 hand labels and
    `exam_hint` appearing three times in all of it, one split leaves a class
    with n=1 in the test set, where the F1 is either 0 or 1 and means neither.
    Cross-validation predicts every sentence exactly once, from a model that
    never saw it, and the pooled confusion matrix is over all 146.

    Weak-labelled sentences join each fold's training set, never its test set.
    """
    from sklearn.model_selection import StratifiedKFold

    rows = read_weak_labels(weak_path)
    gold = read_gold(gold_path)
    if not gold:
        raise SystemExit(f"no hand labels in {gold_path}")

    by_key = {(r["video_id"], int(r["index"])): r for r in rows}
    keys = [k for k in gold if k in by_key]
    texts = [by_key[k]["text"] for k in keys]
    truth = [gold[k] for k in keys]

    weak_rows = [
        r for r in rows
        if (r["video_id"], int(r["index"])) not in gold
        and r["weak_label"] and float(r["agreement"]) >= min_agreement
    ]

    # Classes with fewer members than folds cannot be stratified across them.
    counts = Counter(truth)
    usable_folds = min(folds, min(counts.values()))
    if usable_folds < folds:
        log.warning("reducing to %d fold(s): rarest class has %d example(s)",
                    usable_folds, min(counts.values()))

    splitter = StratifiedKFold(n_splits=usable_folds, shuffle=True,
                               random_state=seed)
    predicted = [None] * len(keys)
    for fold, (train_idx, test_idx) in enumerate(splitter.split(texts, truth)):
        fold_texts = [texts[i] for i in train_idx] + [r["text"] for r in weak_rows]
        fold_labels = [truth[i] for i in train_idx] + [
            r["weak_label"] for r in weak_rows
        ]
        if model == "distilbert":
            fold_predictions = _distilbert_fold(
                list(zip(fold_texts, fold_labels)),
                [texts[i] for i in test_idx],
                sorted(set(truth)), epochs=epochs, seed=seed, device=device,
            )
            for i, label in zip(test_idx, fold_predictions):
                predicted[i] = label
        else:
            router = TfidfLogRegRouter(min_confidence=0.4)
            router.fit(fold_texts, fold_labels)
            for i, decision in zip(
                test_idx, router.predict_batch([texts[i] for i in test_idx])
            ):
                predicted[i] = decision.label
        log.info("fold %d of %d done", fold + 1, usable_folds)

    labels = sorted(set(truth) | set(p for p in predicted if p))
    score = score_router(
        truth, predicted, labels=labels,
        items=[{"index": k[1], "timestamp": None, "note": t[:70]}
               for k, t in zip(keys, texts)],
    )
    return {"score": score, "folds": usable_folds, "n": len(keys),
            "weak_added": len(weak_rows), "counts": dict(counts), "model": model}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weak-label", action="store_true",
                        help="apply the labelling functions to every cached lecture")
    parser.add_argument("--train", action="store_true",
                        help="fit the TF-IDF baseline and score it on the gold set")
    parser.add_argument("--min-agreement", type=float, default=0.6)
    parser.add_argument("--test-fraction", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--distilbert", action="store_true",
                        help="fine-tune DistilBERT (v2) on the same split as v1")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--cross-validate", action="store_true",
                        help="stratified k-fold over the hand labels (recommended)")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--weak-only", action="store_true",
                        help="ablation: train without the hand-labelled half")
    parser.add_argument("--weak-path", default=str(WEAK_PATH))
    parser.add_argument("--gold", default=str(GOLD_PATH))
    parser.add_argument("--checkpoint", default=str(CHECKPOINT))
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
    config = load_config()

    if args.weak_label:
        rows = load_corpus(config.resolve_path("paths.cache"))
        write_weak_labels(rows, Path(args.weak_path))

    if args.train:
        result = train(
            weak_path=Path(args.weak_path), gold_path=Path(args.gold),
            checkpoint=Path(args.checkpoint), min_agreement=args.min_agreement,
            test_fraction=args.test_fraction, seed=args.seed,
            weak_only=args.weak_only,
        )
        print()
        print(router_report(result["score"], "TRANSCRIPT ROUTER v1 (TF-IDF + LogReg)"))
        print()
        print("  cue phrases the model learned:")
        for label, features in result["router"].top_features(6).items():
            print(f"    {label:<14}{', '.join(features)}")

    if args.cross_validate:
        result = cross_validate(
            weak_path=Path(args.weak_path), gold_path=Path(args.gold),
            folds=args.folds, min_agreement=args.min_agreement, seed=args.seed,
            model="distilbert" if args.distilbert else "tfidf", epochs=args.epochs,
        )
        name = ("v2 (DistilBERT)" if result["model"] == "distilbert"
                else "v1 (TF-IDF + LogReg)")
        print()
        print(router_report(
            result["score"],
            f"TRANSCRIPT ROUTER {name}, {result['folds']}-fold CV "
            f"over {result['n']} hand-labelled sentence(s), "
            f"+{result['weak_added']} weak",
        ))

    if args.distilbert and not args.cross_validate:
        result = train_distilbert(
            weak_path=Path(args.weak_path), gold_path=Path(args.gold),
            epochs=args.epochs, test_fraction=args.test_fraction, seed=args.seed,
        )
        print()
        print(router_report(
            result["score"],
            f"TRANSCRIPT ROUTER v2 (DistilBERT), train {result['train_size']} "
            f"/ test {result['test_size']}",
        ))

    if not any([args.weak_label, args.train, args.cross_validate, args.distilbert]):
        parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
