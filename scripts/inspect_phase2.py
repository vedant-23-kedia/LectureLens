"""Print Phase 2 output for a cached lecture, for eyeballing quality.

    python scripts/inspect_phase2.py OgbBtDCNELA

Also cross-checks board changes against the transcript sections and the
creator's chapters: if the board changes roughly when the topic does, the two
branches are seeing the same lecture, which is what Phase 5 will rely on.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lecturelens.config import load_config                      # noqa: E402
from lecturelens.schema import format_timestamp                 # noqa: E402


def load(cache_dir: Path, name: str):
    path = cache_dir / f"{name}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("video_id")
    args = parser.parse_args()

    cache_dir = load_config().resolve_path("paths.cache") / args.video_id
    keyframes = load(cache_dir, "keyframes")
    if not keyframes:
        print(f"no keyframe cache for {args.video_id}")
        return 1
    boards = load(cache_dir, "board_preprocess")

    print("=" * 78)
    print(f"PHASE 2 OUTPUT  -  {args.video_id}")
    print("=" * 78)

    print("\nKEYFRAME STATS")
    for key, value in keyframes["stats"].items():
        print(f"  {key:<24} {value}")

    if boards:
        print("\nPREPROCESSING STATS")
        for key, value in boards["stats"].items():
            print(f"  {key:<24} {value}")

    print(f"\nBOARD STATES ({len(keyframes['keyframes'])})")
    board_by_index = {b["index"]: b for b in (boards or {}).get("boards", [])}
    for k in keyframes["keyframes"]:
        board = board_by_index.get(k["index"], {})
        flags = [
            name for name, key in
            (("cropped", "cropped"), ("de-personed", "person_removed"),
             ("inverted", "inverted"))
            if board.get(key)
        ]
        shape = board.get("final_shape")
        print(f"  #{k['index']:>2} {format_timestamp(k['timestamp']):>7}  "
              f"score={k['change_score']:.4f}  {k['reason']:<13} "
              f"{'x'.join(str(s) for s in reversed(shape)) if shape else '':>10}  "
              f"{', '.join(flags)}")

    # ---- cross-checks ----------------------------------------------------
    segment = load(cache_dir, "segment")
    ingest = load(cache_dir, "ingest")
    metadata = load(cache_dir, "metadata")
    chapters = (ingest or {}).get("reference_chapters") or \
               (metadata or {}).get("chapters") or []

    board_times = [k["timestamp"] for k in keyframes["keyframes"]
                   if k["reason"] == "board_change"]

    if board_times and segment:
        section_starts = [s["start"] for s in segment["sections"]]
        print(f"\nBOARD CHANGES vs {len(section_starts)} TRANSCRIPT SECTIONS")
        for t in board_times:
            nearest = min(section_starts, key=lambda s: abs(s - t))
            print(f"  board change {format_timestamp(t):>7}  ->  nearest section "
                  f"{format_timestamp(nearest):>7}  ({abs(nearest - t):5.1f}s away)")

    if board_times and chapters:
        chapter_starts = [c["start"] for c in chapters]
        within = sum(
            1 for t in board_times
            if min(abs(c - t) for c in chapter_starts) <= 20
        )
        print(f"\nBOARD CHANGES vs {len(chapter_starts)} CREATOR CHAPTERS")
        print(f"  {within}/{len(board_times)} board changes fall within 20s of a "
              f"chapter boundary ({within / len(board_times):.0%})")
        covered = sum(
            1 for c in chapter_starts
            if min(abs(t - c) for t in board_times) <= 20
        )
        print(f"  {covered}/{len(chapter_starts)} chapters have a board change "
              f"within 20s ({covered / len(chapter_starts):.0%})")

    return 0


if __name__ == "__main__":
    sys.exit(main())
