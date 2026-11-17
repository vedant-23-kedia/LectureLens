"""Summarise the human quiz ratings for every lecture that has them.

Driver for lecturelens/evaluation/eval_quiz.py. Ratings are collected in the
labelling app; there is no automatic substitute, because a question can be
grammatical, on-topic and still factually wrong, and nothing in the pipeline
can tell the difference.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lecturelens.config import load_config                      # noqa: E402
from lecturelens.evaluation.eval_quiz import (                   # noqa: E402
    load_ratings,
    report,
    summarise,
)

OUT = ROOT / "evaluation" / "results" / "phase8_quiz.txt"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args(argv)

    config = load_config()
    labels = config.resolve_path("paths.labels")
    cache = config.resolve_path("paths.cache")

    files = sorted(labels.glob("quiz_ratings_*.json"))
    if not files:
        print("No quiz ratings found. Rate them in the labelling app:")
        print("  streamlit run app/labeling_app.py  ->  Quiz ratings tab")
        return 1

    blocks, payload = [], {}
    for path in files:
        video_id = path.stem.replace("quiz_ratings_", "")
        quiz_path = cache / video_id / "quiz.json"
        if not quiz_path.exists():
            print(f"  {video_id}: no quiz.json cached; run --stages quiz")
            continue
        quiz = json.loads(quiz_path.read_text(encoding="utf-8"))
        summary = summarise(quiz, load_ratings(path))
        payload[video_id] = summary
        blocks.append(report(summary, f"QUIZ RATINGS - {video_id}"))

    if not blocks:
        print("Nothing to summarise.")
        return 1

    text = "\n\n".join(blocks) + "\n"
    print("\n" + text)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps(payload, indent=2),
                                        encoding="utf-8")
    print(f"written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
