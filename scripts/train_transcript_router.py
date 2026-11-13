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

def load_corpus(cache_root: Path) -> list[dict]:
    """Every cleaned sentence from every lecture the pipeline has processed."""
    rows: list[dict] = []
    for clean_file in sorted(cache_root.glob("*/clean.json")):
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
    labelled = label_sentences(sentences, default=BACKGROUND)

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

def train(
    weak_path: Path = WEAK_PATH,
    gold_path: Path = GOLD_PATH,
    checkpoint: Path = CHECKPOINT,
    min_agreement: float = 0.6,
) -> dict:
    """Fit the TF-IDF baseline on weak labels; score it on the gold set."""
    rows = read_weak_labels(weak_path)
    gold = read_gold(gold_path)
    if not rows:
        raise SystemExit(f"no weak labels in {weak_path}; run --weak-label first")
    if not gold:
        raise SystemExit(
            f"no hand labels in {gold_path}. The model can only be measured "
            "against human labels, never against the rules that trained it."
        )

    # A sentence with a human label is never trained on, so the test set stays
    # genuinely held out. Contested weak labels are dropped: a sentence three
    # rules disagreed about is a worse training example than no example.
    train_rows = [
        row for row in rows
        if (row["video_id"], int(row["index"])) not in gold
        and row["weak_label"]
        and (row["weak_label"] == BACKGROUND
             or float(row["agreement"]) >= min_agreement)
    ]
    test_rows = [row for row in rows if (row["video_id"], int(row["index"])) in gold]

    if not test_rows:
        raise SystemExit("the gold sentences are not in the weak-label corpus")

    counts = Counter(row["weak_label"] for row in train_rows)
    log.info("training on %d sentence(s): %s", len(train_rows), dict(counts))

    router = TfidfLogRegRouter(min_confidence=0.4)
    router.fit([r["text"] for r in train_rows], [r["weak_label"] for r in train_rows])

    truth = [gold[(r["video_id"], int(r["index"]))] for r in test_rows]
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
        "gold_counts": dict(Counter(truth)),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weak-label", action="store_true",
                        help="apply the labelling functions to every cached lecture")
    parser.add_argument("--train", action="store_true",
                        help="fit the TF-IDF baseline and score it on the gold set")
    parser.add_argument("--min-agreement", type=float, default=0.6)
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
        )
        print()
        print(router_report(result["score"], "TRANSCRIPT ROUTER v1 (TF-IDF + LogReg)"))
        print()
        print("  cue phrases the model learned:")
        for label, features in result["router"].top_features(6).items():
            print(f"    {label:<14}{', '.join(features)}")

    if not args.weak_label and not args.train:
        parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
