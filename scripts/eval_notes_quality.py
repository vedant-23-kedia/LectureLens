"""Score every lecture's notes against the faults a human review found.

    python scripts/eval_notes_quality.py
    python scripts/eval_notes_quality.py --lectures OgbBtDCNELA
    python scripts/eval_notes_quality.py --fail-on-faults   # for a check

A review of the Ray Optics notes named six faults. Fixing them in one lecture
is worth little; this is how the fix is kept. Driver for
lecturelens/evaluation/eval_notes.py - see that module for what each count is
and, more importantly, for what it is not.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lecturelens.config import load_config                        # noqa: E402
from lecturelens.evaluation.eval_notes import (                   # noqa: E402
    evaluate_notes,
    report,
)

OUT = ROOT / "evaluation" / "results" / "notes_quality.txt"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lectures", default="",
                        help="comma-separated video ids (default: all cached)")
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--fail-on-faults", action="store_true",
                        help="exit non-zero if any fault remains, so this can "
                             "run as a check rather than a report")
    args = parser.parse_args(argv)

    cache = load_config().resolve_path("paths.cache")
    wanted = [x for x in args.lectures.split(",") if x]

    results = []
    for folder in sorted(cache.iterdir()):
        if wanted and folder.name not in wanted:
            continue
        notes = folder / "notes.json"
        if notes.exists():
            results.append(evaluate_notes(notes))

    if not results:
        print("No notes found to score. Run the pipeline first.")
        return 1

    text = report(results, "NOTES QUALITY - AGAINST A HUMAN REVIEW")
    print("\n" + text + "\n")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text + "\n", encoding="utf-8")
    out.with_suffix(".json").write_text(
        json.dumps([q.to_dict() for q in results], indent=2,
                   ensure_ascii=False), encoding="utf-8")
    print(f"written to {out}")

    total = sum(q.faults for q in results)
    if args.fail_on_faults and total:
        print(f"\n{total} fault(s) remain across {len(results)} lecture(s).")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
