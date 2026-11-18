"""Score every lecture that has human-written reference notes.

Driver for lecturelens/evaluation/eval_summary.py. Finds each
data/labels/reference_notes_<video_id>.json, scores the cached notes for that
lecture against it, and writes the table.

To compare summarisers, regenerate the notes with each one first:

    python -m lecturelens.pipeline <source> --stages notes --summariser bart

and this picks up whichever is currently cached, recording which one it was so
a table can never silently mix them.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lecturelens.config import load_config                      # noqa: E402
from lecturelens.evaluation.eval_summary import (                # noqa: E402
    evaluate_summary,
    report,
)

OUT = ROOT / "evaluation" / "results" / "phase8_summary.txt"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--skip-bertscore", action="store_true")
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--max-controls", type=int, default=3,
                        help="how many other lectures to score the "
                             "same reference against; -1 for all, "
                             "0 for none")
    args = parser.parse_args(argv)

    config = load_config()
    labels = config.resolve_path("paths.labels")
    cache = config.resolve_path("paths.cache")

    references = sorted(labels.glob("reference_notes_*.json"))
    if not references:
        print("No reference notes found. Write them in the labelling app:")
        print("  streamlit run app/labeling_app.py  ->  Reference notes tab")
        return 1

    scores, lines = [], []
    for reference in references:
        video_id = reference.stem.replace("reference_notes_", "")
        notes = cache / video_id / "notes.json"
        if not notes.exists():
            print(f"  {video_id}: no notes.json cached; run --stages notes")
            continue
        summariser = json.loads(notes.read_text(encoding="utf-8")).get(
            "stats", {}).get("requested_summariser", "unknown")
        # The same reference, scored against other lectures' notes. Without
        # it the headline is unreadable: unrescaled BERTScore does not start
        # at zero, and two unrelated pieces of fluent English already reach
        # the high seventies. One control is a different subject, one is the
        # same subject taught elsewhere, and the real score has to beat both.
        controls = [c / "notes.json" for c in sorted(cache.iterdir())
                    if c.name != video_id and (c / "notes.json").exists()]
        if args.max_controls >= 0:
            controls = controls[:args.max_controls]
        score = evaluate_summary(
            reference, notes, summariser=f"{summariser} ({video_id})",
            device=args.device, skip_bertscore=args.skip_bertscore,
            control_notes=controls,
        )
        scores.append(score)
        lines.append(f"{video_id}: {score.pairs} pair(s), summariser "
                     f"{summariser}")

    if not scores:
        print("Nothing to score.")
        return 1

    text = report(scores, "PHASE 8 - SUMMARY QUALITY")
    text += "\n\n" + "\n".join(lines) + "\n"
    print("\n" + text)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    out.with_suffix(".json").write_text(
        json.dumps([s.to_dict() for s in scores], indent=2), encoding="utf-8")
    print(f"written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
