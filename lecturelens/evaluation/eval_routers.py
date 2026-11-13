"""Scoring the routers: accuracy, per-class P/R/F1, confusion matrix.

Used for both gating networks - the board router (Phase 3) and the transcript
router (Phase 4) - because both answer the same kind of question and both need
the same evidence before a version is called better than the one it replaces.

Reports macro-averaged F1 alongside accuracy. With skewed classes, accuracy
flatters a model that simply predicts the majority class, while macro F1 makes
it pay for the classes it ignores.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, asdict, field
from pathlib import Path

log = logging.getLogger(__name__)


@dataclass
class RouterScore:
    accuracy: float
    macro_f1: float
    per_class: dict[str, dict[str, float]]
    confusion: dict[str, dict[str, int]]
    labels: list[str]
    n: int
    errors: list[dict] = field(default_factory=list)
    subset: str = "all"

    def to_dict(self) -> dict:
        return asdict(self)

    def summary(self) -> str:
        return (
            f"accuracy {self.accuracy:.1%}  macro-F1 {self.macro_f1:.3f}  "
            f"(n={self.n}, {self.subset})"
        )

    def confusion_table(self) -> str:
        """A plain-text confusion matrix, rows = truth, columns = prediction."""
        width = max(11, *(len(label) for label in self.labels)) + 1
        header = " " * width + "".join(f"{label[:9]:>10}" for label in self.labels)
        lines = ["rows = truth, columns = predicted", header]
        for truth in self.labels:
            row = f"{truth:<{width}}"
            for predicted in self.labels:
                row += f"{self.confusion[truth][predicted]:>10}"
            lines.append(row)
        return "\n".join(lines)


def score_router(
    truth: list[str],
    predicted: list[str],
    labels: list[str] | None = None,
    items: list[dict] | None = None,
    subset: str = "all",
) -> RouterScore:
    """Score one router's predictions against gold labels."""
    if len(truth) != len(predicted):
        raise ValueError(
            f"{len(truth)} gold labels but {len(predicted)} predictions"
        )
    if not truth:
        raise ValueError("nothing to score")

    labels = labels or sorted(set(truth) | set(predicted))

    confusion = {t: {p: 0 for p in labels} for t in labels}
    for t, p in zip(truth, predicted):
        confusion[t][p] += 1

    per_class: dict[str, dict[str, float]] = {}
    f1s: list[float] = []
    for label in labels:
        tp = confusion[label][label]
        fp = sum(confusion[t][label] for t in labels if t != label)
        fn = sum(confusion[label][p] for p in labels if p != label)
        support = tp + fn

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": support,
        }
        # A class with no gold examples cannot be averaged over fairly.
        if support:
            f1s.append(f1)

    correct = sum(1 for t, p in zip(truth, predicted) if t == p)
    errors = []
    for i, (t, p) in enumerate(zip(truth, predicted)):
        if t == p:
            continue
        entry = {"position": i, "truth": t, "predicted": p}
        if items and i < len(items):
            entry.update(items[i])
        errors.append(entry)

    return RouterScore(
        accuracy=correct / len(truth),
        macro_f1=sum(f1s) / len(f1s) if f1s else 0.0,
        per_class=per_class,
        confusion=confusion,
        labels=list(labels),
        n=len(truth),
        errors=errors,
        subset=subset,
    )


def load_board_labels(path: str | Path) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data["labels"]


def evaluate_board_router(
    labels_path: str | Path,
    routes_path: str | Path,
    content_only: bool = False,
) -> RouterScore:
    """Score a cached board_route.json against gold labels.

    `content_only` drops frames marked as having no lecture content (an intro
    card, an outro handle). Those are unanswerable under a four-class taxonomy
    that has no "none" option, so scoring them measures the taxonomy rather than
    the router - worth reporting both ways.
    """
    gold = load_board_labels(labels_path)
    routes = json.loads(Path(routes_path).read_text(encoding="utf-8"))["routes"]
    by_index = {r["index"]: r for r in routes}

    truth: list[str] = []
    predicted: list[str] = []
    items: list[dict] = []
    for entry in gold:
        route = by_index.get(entry["index"])
        if route is None:
            continue
        if content_only and not entry.get("content", True):
            continue
        truth.append(entry["label"])
        predicted.append(route["label"])
        items.append({
            "index": entry["index"],
            # The gold file need not repeat the timestamp: the route it is
            # matched against already carries one, and demanding it in both
            # places makes a hand-written label file fail on a field that only
            # exists to make the error list readable.
            "timestamp": entry.get("timestamp", route.get("timestamp")),
            "mixed": entry.get("mixed", False),
            "note": entry.get("note", ""),
            "confidence": route.get("confidence"),
        })

    return score_router(
        truth, predicted,
        labels=["printed", "handwriting", "equation", "diagram"],
        items=items,
        subset="content frames only" if content_only else "all frames",
    )


def report(score: RouterScore, title: str = "ROUTER") -> str:
    """A human-readable block for the terminal and the write-up."""
    lines = [f"{title}: {score.summary()}", ""]
    lines.append(f"  {'class':<14}{'prec':>8}{'recall':>8}{'f1':>8}{'n':>6}")
    for label in score.labels:
        metrics = score.per_class[label]
        lines.append(
            f"  {label:<14}{metrics['precision']:>8.2f}{metrics['recall']:>8.2f}"
            f"{metrics['f1']:>8.2f}{metrics['support']:>6}"
        )
    lines.append("")
    lines.append(score.confusion_table())
    if score.errors:
        lines.append("")
        lines.append(f"  {len(score.errors)} error(s):")
        for error in score.errors:
            where = (
                f"#{error['index']} @{error['timestamp']}s"
                if "index" in error else f"item {error['position']}"
            )
            mixed = " [mixed slide]" if error.get("mixed") else ""
            lines.append(
                f"    {where:<16} truth={error['truth']:<12} "
                f"predicted={error['predicted']:<12}{mixed}"
            )
            if error.get("note"):
                lines.append(f"        {error['note']}")
    return "\n".join(lines)
