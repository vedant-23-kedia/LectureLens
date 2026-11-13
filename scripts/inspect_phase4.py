"""Reproduce every Phase 4 number, and write the table the report needs.

    python scripts/inspect_phase4.py              # all tagged lectures
    python scripts/inspect_phase4.py --no-write   # print only

Two questions:

1. **How well does the router classify?** Per-class precision, recall and F1
   with a confusion matrix, cross-validated over the hand-labelled sentences,
   never against the rules that trained it.
2. **What does it do to a real lecture?** The label distribution per lecture,
   the sentences it filters as off-topic and the ones it highlights as exam
   hints - which is what Phase 6 will consume.

The per-lecture part reads the cache and runs no model. The scoring refits the
baseline per fold, which takes a few seconds.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lecturelens.config import load_config                           # noqa: E402
from lecturelens.evaluation.eval_routers import (                    # noqa: E402
    report as router_report,
)
from lecturelens.schema import format_timestamp                      # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_transcript_router import cross_validate, read_gold        # noqa: E402


def section(title: str) -> str:
    return f"\n{title}\n{'=' * len(title)}"


def lecture_report(cache_dir: Path, video_id: str) -> str:
    path = cache_dir / "transcript_route.json"
    if not path.exists():
        return f"\n{video_id}: not tagged yet (run --stages transcript_route)"

    data = json.loads(path.read_text(encoding="utf-8"))
    rows, stats = data["sentences"], data["stats"]

    lines = [f"\n{'#' * 78}\n# {video_id}\n{'#' * 78}"]
    lines.append(section("DISCOURSE LABELS"))
    lines.append(f"  {'class':<14}{'sentences':>11}{'share':>8}")
    total = max(1, len(rows))
    for label, count in sorted(stats["label_counts"].items(),
                               key=lambda kv: -kv[1]):
        lines.append(f"  {label:<14}{count:>11}{count / total:>8.0%}")
    lines.append("")
    lines.append(f"  {len(rows)} sentence(s) tagged by {stats['router']}; "
                 f"{stats['ambiguous']} below the confidence floor")

    off_topic = [r for r in rows if r["off_topic"]]
    lines.append(section("FILTERED AS OFF-TOPIC"))
    if not off_topic:
        lines.append("  none")
    for row in off_topic:
        lines.append(f"  {format_timestamp(row['start']):>8}  "
                     f"conf {row['confidence']:.2f}  {row['text'][:80]}")

    hints = [r for r in rows if r["exam_hint"]]
    lines.append(section("HIGHLIGHTED AS EXAM HINTS"))
    if not hints:
        lines.append("  none")
    for row in hints:
        flag = "  <- low confidence" if row["ambiguous"] else ""
        lines.append(f"  {format_timestamp(row['start']):>8}  "
                     f"conf {row['confidence']:.2f}  {row['text'][:80]}{flag}")
    return "\n".join(lines)


def variants_report(gold_path: Path, folds: int) -> str:
    """Rules, model and hybrid on the same sentences under the same protocol."""
    import csv

    from sklearn.model_selection import StratifiedKFold

    from lecturelens.evaluation.eval_routers import score_router
    from lecturelens.nlp.weak_labels import weak_label
    from lecturelens.routers.transcript_router import HybridRouter, TfidfLogRegRouter

    rows = list(csv.DictReader(gold_path.open(encoding="utf-8")))
    texts = [r["text"] for r in rows]
    truth = [r["label"] for r in rows]

    # The rules are fixed, so they need no folds - they never saw training data.
    rules = [weak_label(t, default="explanation")[0] for t in texts]

    model_pred: list = [None] * len(rows)
    hybrid_pred: list = [None] * len(rows)
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=0)
    for train_idx, test_idx in splitter.split(texts, truth):
        fitted = TfidfLogRegRouter(min_confidence=0.4).fit(
            [texts[i] for i in train_idx], [truth[i] for i in train_idx]
        )
        hybrid = HybridRouter(fitted)
        for i, decision in zip(test_idx, fitted.predict_batch(
                [texts[i] for i in test_idx])):
            model_pred[i] = decision.label
        for i, decision in zip(test_idx, hybrid.predict_batch(
                [texts[i] for i in test_idx])):
            hybrid_pred[i] = decision.label

    out = [section("ROUTER VARIANTS, SAME SENTENCES, SAME PROTOCOL")]
    out.append(
        "  The model and the hybrid are cross-validated; the labelling\n"
        "  functions are fixed and never trained, so they are scored directly.\n"
    )
    table = [("variant", "accuracy", "macro-F1", "off_topic F1", "exam_hint F1")]
    for name, predicted in (
        ("labelling functions", rules),
        ("v1 TF-IDF + LogReg", model_pred),
        ("hybrid (shipped)", hybrid_pred),
    ):
        labels = sorted(set(truth) | set(p for p in predicted if p))
        score = score_router(truth, predicted, labels=labels)
        table.append((
            name, f"{score.accuracy:.1%}", f"{score.macro_f1:.3f}",
            f"{score.per_class.get('off_topic', {}).get('f1', 0):.2f}",
            f"{score.per_class.get('exam_hint', {}).get('f1', 0):.2f}",
        ))
    widths = [max(len(r[i]) for r in table) for i in range(len(table[0]))]
    for row in table:
        out.append("  " + "  ".join(c.ljust(w) for c, w in zip(row, widths)))
    out.append(
        "\n  The model never predicts off-topic or exam hint: 7 and 3 examples\n"
        "  in the whole corpus is too few to learn. Those are also the two\n"
        "  classes the pipeline acts on, and the two a cue-phrase rule is best\n"
        "  at, so the shipped router takes them from the rules and everything\n"
        "  else from the model."
    )
    return "\n".join(out)


def scoring_report(gold_path: Path, folds: int) -> str:
    gold = read_gold(gold_path)
    if not gold:
        return section("ROUTER vs GOLD") + f"\n  no hand labels at {gold_path}"

    result = cross_validate(folds=folds)
    out = [section("ROUTER vs GOLD")]
    out.append(router_report(
        result["score"],
        f"v1 TF-IDF + LogReg, {result['folds']}-fold CV over {result['n']} "
        f"hand-labelled sentence(s)",
    ))
    out.append("")
    out.append("  Class support in the gold set: "
               + ", ".join(f"{k}={v}" for k, v in sorted(result["counts"].items())))
    out.append(
        "  exam_hint and off_topic are too rare in this corpus to learn or to\n"
        "  measure - the model fits them perfectly in training and generalises\n"
        "  to neither, which is a data problem rather than a model one."
    )
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video_id", nargs="*")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args(argv)

    config = load_config()
    cache_root = config.resolve_path("paths.cache")
    labels_dir = config.resolve_path("paths.labels")
    results_dir = config.resolve_path("paths.results")

    video_ids = args.video_id or sorted(
        p.parent.name for p in cache_root.glob("*/transcript_route.json")
    )
    chunks = [lecture_report(cache_root / vid, vid) for vid in video_ids]
    gold_csv = labels_dir / "transcript_sentences.csv"
    chunks.append(scoring_report(gold_csv, args.folds))
    if gold_csv.exists():
        chunks.append(variants_report(gold_csv, min(args.folds, 3)))
    text = "\n".join(chunks)
    print(text)

    if not args.no_write:
        out = results_dir / "phase4_report.txt"
        out.write_text(text, encoding="utf-8")
        print(f"\nwritten to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
