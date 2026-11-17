"""Score the generated quiz against human ratings.

The brief asks for a human rating of each question on relevance, correctness
and difficulty. There is no automatic stand-in for this: a question can be
grammatical, on-topic and still wrong, and nothing in the pipeline knows the
difference. So the measurement is a person's judgement, collected through the
labelling app and summarised here.

What this file does add is the arithmetic that is easy to get wrong when
reporting it:

- **Means per dimension, not one blended score.** A quiz can be highly
  relevant and factually wrong, and averaging those into a single number hides
  exactly the failure worth reporting.
- **Means per Bloom's level.** The generator aims at remember / understand /
  apply, and the interesting question is whether the harder levels degrade.
- **The share rated unusable**, which matters more than the mean. A set
  averaging 4 out of 5 with one in six questions factually wrong is not usable
  as revision material, and the mean alone will not say so.
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from pathlib import Path

log = logging.getLogger(__name__)

DIMENSIONS = ("relevance", "correctness", "difficulty")

#: Below this, a question is not usable as revision material.
UNUSABLE_BELOW = 3


def load_ratings(path: str | Path) -> dict:
    path = Path(path)
    if not path.exists():
        return {"video_id": "", "ratings": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        data.setdefault("ratings", {})
        return data
    except (ValueError, OSError) as exc:
        log.warning("could not read %s: %s", path, exc)
        return {"video_id": "", "ratings": {}}


def save_ratings(path: str | Path, store: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(store, indent=2, ensure_ascii=False),
                         encoding="utf-8")
    temporary.replace(path)


def put_rating(store: dict, index: int, scores: dict) -> dict:
    """Record one question's ratings, keeping only the known dimensions."""
    store["ratings"][str(index)] = {
        d: int(scores[d]) for d in DIMENSIONS if scores.get(d)
    }
    return store


def summarise(quiz: dict, ratings: dict) -> dict:
    """Aggregate ratings over a quiz, by dimension and by Bloom's level."""
    questions = quiz.get("questions", [])
    rated = ratings.get("ratings", {})

    totals: dict[str, list[int]] = defaultdict(list)
    by_bloom: dict[str, dict[str, list[int]]] = defaultdict(
        lambda: defaultdict(list))
    unusable = 0

    for index, question in enumerate(questions):
        scores = rated.get(str(index))
        if not scores:
            continue
        bloom = question.get("bloom", "unknown")
        for dimension in DIMENSIONS:
            if dimension in scores:
                totals[dimension].append(scores[dimension])
                by_bloom[bloom][dimension].append(scores[dimension])
        # Correctness is the one that decides usability: a question that is
        # relevant and factually wrong is worse than useless for revision.
        if scores.get("correctness", 5) < UNUSABLE_BELOW:
            unusable += 1

    def mean(values: list[int]) -> float | None:
        return round(sum(values) / len(values), 2) if values else None

    return {
        "questions": len(questions),
        "rated": len(rated),
        "means": {d: mean(totals[d]) for d in DIMENSIONS},
        "by_bloom": {
            bloom: {d: mean(scores[d]) for d in DIMENSIONS}
            for bloom, scores in sorted(by_bloom.items())
        },
        "unusable": unusable,
        "unusable_share": (round(unusable / len(rated), 3) if rated else None),
    }


def report(summary: dict, title: str = "QUIZ RATINGS") -> str:
    lines = [title, "=" * len(title), ""]
    if not summary.get("rated"):
        return "\n".join(lines + ["nothing rated yet"])

    lines.append(f"{summary['rated']} of {summary['questions']} questions rated")
    lines.append("")
    lines.append(f"{'dimension':14}{'mean (1-5)':>12}")
    for dimension in DIMENSIONS:
        value = summary["means"].get(dimension)
        lines.append(f"{dimension:14}{value if value is not None else '-':>12}")

    if summary.get("by_bloom"):
        lines += ["", f"{'bloom level':14}"
                  + "".join(f"{d[:11]:>13}" for d in DIMENSIONS)]
        for bloom, means in summary["by_bloom"].items():
            row = f"{bloom:14}"
            for dimension in DIMENSIONS:
                value = means.get(dimension)
                row += f"{value if value is not None else '-':>13}"
            lines.append(row)

    share = summary.get("unusable_share")
    lines += [
        "",
        f"rated factually doubtful (correctness < {UNUSABLE_BELOW}): "
        f"{summary['unusable']}"
        + (f" ({share * 100:.0f}% of those rated)" if share is not None else ""),
        "",
        "The share above matters more than the means. A quiz averaging 4 out "
        "of 5 with one",
        "question in six factually wrong is not usable revision material, and "
        "the mean alone",
        "does not say so.",
    ]
    return "\n".join(lines)
