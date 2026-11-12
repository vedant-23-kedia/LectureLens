"""Print Phase 1 output for a cached lecture, for eyeballing quality.

    python scripts/inspect_phase1.py OgbBtDCNELA
    python scripts/inspect_phase1.py OgbBtDCNELA --sentences 5
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lecturelens.config import load_config          # noqa: E402
from lecturelens.schema import Section, format_timestamp, youtube_link  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("video_id")
    parser.add_argument("--sentences", type=int, default=3,
                        help="sentences to show per section")
    args = parser.parse_args()

    config = load_config()
    cache_dir = config.resolve_path("paths.cache") / args.video_id
    if not cache_dir.exists():
        print(f"no cache for {args.video_id} at {cache_dir}")
        return 1

    import json

    clean = json.loads((cache_dir / "clean.json").read_text(encoding="utf-8"))
    segment = json.loads((cache_dir / "segment.json").read_text(encoding="utf-8"))
    sections = [Section.from_dict(s) for s in segment["sections"]]

    print("=" * 78)
    print(f"PHASE 1 OUTPUT  -  {args.video_id}")
    print("=" * 78)

    print("\nCLEANING STATS")
    for key, value in clean["stats"].items():
        print(f"  {key:<24} {value}")

    print("\nSEGMENTATION STATS")
    for key, value in segment["stats"].items():
        if key == "section_seconds":
            value = ", ".join(f"{v:.0f}s" for v in value)
        print(f"  {key:<24} {value}")

    total = sections[-1].end if sections else 0.0
    print(f"\nCHAPTERS  ({len(sections)} sections over {format_timestamp(total)})")
    for s in sections:
        print(f"  {format_timestamp(s.start):>8}  {youtube_link(args.video_id, s.start)}")

    print("\nSECTIONS")
    for s in sections:
        span = f"{format_timestamp(s.start)} - {format_timestamp(s.end)}"
        print(f"\n--- Section {s.index}  [{span}]  "
              f"{len(s.sentences)} sentences, {s.duration:.0f}s ---")
        for sentence in s.sentences[: args.sentences]:
            print(f"  [{format_timestamp(sentence.start)}] {sentence.text}")
        if len(s.sentences) > args.sentences:
            print(f"  ... {len(s.sentences) - args.sentences} more")

    return 0


if __name__ == "__main__":
    sys.exit(main())
