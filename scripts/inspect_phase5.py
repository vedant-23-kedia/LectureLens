"""Reproduce every Phase 5 number and show what a fused section looks like.

    python scripts/inspect_phase5.py
    python scripts/inspect_phase5.py OgbBtDCNELA --no-write

Three questions:

1. **Do the branches describe the same lecture?** Alignment coverage - boards
   that reached a section, sections that got a board.
2. **Are the cross-modal links right?** Precision, recall and abstention
   accuracy against hand adjudication. The resolution *rate* is deliberately
   not the headline: a resolver that links every mention to the nearest region
   scores 100% and is useless.
3. **What did the merge decide?** How many board items the transcript
   corroborates, and how many need it and do not get it.

Reads the cache; runs no models.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lecturelens.config import load_config                              # noqa: E402
from lecturelens.evaluation.eval_fusion import (                        # noqa: E402
    evaluate_references,
    report as reference_report,
    trust_breakdown,
)
from lecturelens.schema import format_timestamp                         # noqa: E402


def section(title: str) -> str:
    return f"\n{title}\n{'=' * len(title)}"


def load(cache_dir: Path, name: str):
    path = cache_dir / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def sections_table(fused: dict) -> str:
    lines = [section("FUSED SECTIONS")]
    lines.append(f"  {'sec':>4}{'time':>9}{'sent':>6}{'board':>7}{'links':>7}"
                 f"{'hints':>7}{'off':>5}  dominant board labels")
    for row in fused["sections"]:
        stats = row["stats"]
        labels = ", ".join(
            f"{k}:{v}" for k, v in sorted(
                stats["board_label_counts"].items(), key=lambda kv: -kv[1])[:3]
        )
        lines.append(
            f"  {row['index']:>4}{format_timestamp(row['start']):>9}"
            f"{stats['sentences']:>6}{stats['board_items']:>7}"
            f"{stats['resolved_references']:>7}{stats['exam_hints']:>7}"
            f"{stats['off_topic_sentences']:>5}  {labels}"
        )
    return "\n".join(lines)


def sample_section(fused: dict, limit: int = 1) -> str:
    """One section in full, because the point of Phase 5 is the structure."""
    lines = [section("ONE SECTION IN FULL")]
    candidates = [s for s in fused["sections"] if s["board_items"]
                  and s["stats"]["resolved_references"]]
    chosen = (candidates or fused["sections"])[:limit]
    for row in chosen:
        lines.append(f"\n  section {row['index']}  "
                     f"{format_timestamp(row['start'])}-{format_timestamp(row['end'])}")
        lines.append("\n  spoken:")
        for sentence in row["sentences"][:4]:
            tag = sentence.get("label", "?")
            flag = "  [off-topic]" if sentence.get("off_topic") else ""
            lines.append(f"    [{tag:<11}] {sentence['text'][:76]}{flag}")
        lines.append("\n  board:")
        for item in row["board_items"][:5]:
            content = str(item["content"]).replace("\n", " / ")[:62]
            lines.append(
                f"    b{item['board_index']}r{item['region_order']} "
                f"[{item['label']:<11}] conf {item['confidence']:.2f} "
                f"{item['trust']:<17} {content!r}"
            )
        if row["references"]:
            lines.append("\n  cross-modal links:")
            for link in row["references"]:
                mention = link["mention"]
                lines.append(
                    f"    {format_timestamp(mention['start'])} {mention['text']!r} "
                    f"-> board {link['board_index']} region {link['region_order']} "
                    f"[{link['region_label']}] score {link['score']}"
                )
    return "\n".join(lines)


def inspect(video_id: str, cache_root: Path, labels_dir: Path) -> str:
    cache_dir = cache_root / video_id
    fused = load(cache_dir, "fuse")
    aligned = load(cache_dir, "align")
    if not fused:
        return f"\n{video_id}: no fuse cache; run --stages align,fuse"

    parts = [f"\n{'#' * 78}\n# {video_id}\n{'#' * 78}"]

    parts.append(section("ALIGNMENT COVERAGE"))
    for key, value in (aligned or {}).get("stats", {}).items():
        parts.append(f"  {key:<28}{value}")

    parts.append(sections_table(fused))

    parts.append(section("CONFIDENCE-WEIGHTED MERGE"))
    breakdown = trust_breakdown(cache_dir / "fuse.json")
    parts.append(f"  {breakdown['board_items']} board item(s): "
                 f"{breakdown['trust']}")
    parts.append(f"  {breakdown['with_transcript_support']} corroborated by "
                 f"speech ({breakdown['support_rate']:.0%})")

    gold = labels_dir / f"reference_links_{video_id}.json"
    parts.append(section("CROSS-MODAL REFERENCE RESOLUTION"))
    stats = fused["stats"]
    parts.append(
        f"  {stats['resolved_references']}/{stats['mentions']} mention(s) linked "
        f"({stats['typed_mentions']} typed). The rate is not the metric - see below."
    )
    if gold.exists():
        parts.append("")
        parts.append(reference_report(
            evaluate_references(gold, cache_dir / "fuse.json")
        ))
    else:
        parts.append(f"  no adjudication at {gold.name}; precision unmeasured")

    parts.append(sample_section(fused))
    return "\n".join(parts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video_id", nargs="*")
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args(argv)

    config = load_config()
    cache_root = config.resolve_path("paths.cache")
    labels_dir = config.resolve_path("paths.labels")
    results_dir = config.resolve_path("paths.results")

    video_ids = args.video_id or sorted(
        p.parent.name for p in cache_root.glob("*/fuse.json")
    )
    if not video_ids:
        print("no lecture has Phase 5 output cached yet")
        return 1

    text = "\n".join(inspect(v, cache_root, labels_dir) for v in video_ids)
    print(text)
    if not args.no_write:
        out = results_dir / "phase5_report.txt"
        out.write_text(text, encoding="utf-8")
        print(f"\nwritten to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
