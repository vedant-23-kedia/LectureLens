"""Scoring the fusion layer: alignment coverage and reference precision.

Two things are worth measuring here, and only one of them is obvious.

**Coverage** is the easy one: what share of boards reached a section, what
share of sections got a board. It says whether the two branches are describing
the same lecture at all.

**Reference resolution** is the one that needs care, because the natural
metric is misleading. A resolution *rate* - how many deictic mentions got
linked to something - rewards exactly the wrong behaviour: a resolver that
links every "this formula" to the nearest region scores 100% and is useless.
Measured on the reference lecture before the lookback cap, the rate was 38/40
and most of the links were wrong.

So the gold set records, for each mention a human could adjudicate, either the
board being pointed at *or* that the referent was never captured. Abstention is
then a scorable answer, and the metrics separate:

- **precision** - of the links made, how many are right
- **abstention accuracy** - of the mentions with no captured referent, how many
  were correctly left alone
- **recall** - of the referents that were captured, how many were found

A resolver that links everything has high recall, low precision and zero
abstention accuracy, and the three numbers together say so.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, asdict, field
from pathlib import Path

log = logging.getLogger(__name__)


@dataclass
class ReferenceScore:
    """How well deictic mentions were resolved, against hand adjudication."""

    n: int
    linked: int
    correct_links: int
    should_abstain: int
    correct_abstentions: int
    wrong_links: list[dict] = field(default_factory=list)
    missed: list[dict] = field(default_factory=list)

    @property
    def precision(self) -> float:
        return self.correct_links / self.linked if self.linked else 0.0

    @property
    def abstention_accuracy(self) -> float:
        return (self.correct_abstentions / self.should_abstain
                if self.should_abstain else 0.0)

    @property
    def recall(self) -> float:
        findable = self.n - self.should_abstain
        return self.correct_links / findable if findable else 0.0

    def to_dict(self) -> dict:
        data = asdict(self)
        data.update(precision=round(self.precision, 4),
                    recall=round(self.recall, 4),
                    abstention_accuracy=round(self.abstention_accuracy, 4))
        return data

    def summary(self) -> str:
        return (
            f"precision {self.precision:.0%} ({self.correct_links}/{self.linked} "
            f"links right), recall {self.recall:.0%}, abstained correctly on "
            f"{self.correct_abstentions}/{self.should_abstain}"
        )


def evaluate_references(
    gold_path: str | Path,
    fuse_path: str | Path,
    tolerance: float = 3.0,
) -> ReferenceScore:
    """Score resolved references against hand adjudication.

    Mentions are matched to gold entries by spoken time and phrase, because a
    sentence index shifts whenever cleaning changes and the adjudication should
    survive that.
    """
    gold = json.loads(Path(gold_path).read_text(encoding="utf-8"))
    entries = gold["links"] if isinstance(gold, dict) else gold

    fused = json.loads(Path(fuse_path).read_text(encoding="utf-8"))
    references = fused.get("references", [])

    # The expected board is named by timestamp, never by index. Indices
    # renumber whenever keyframe selection changes - the maximum-gap guarantee
    # took this lecture from 17 boards to 24 - and an index-keyed expectation
    # then scores against a different board while looking like it worked.
    board_index_at = {}
    for section in fused.get("sections", []):
        for item in section.get("board_items", []):
            board_index_at[round(float(item["timestamp"]))] = item["board_index"]

    def expected_index(entry):
        stamp = entry.get("expected_board_time")
        if stamp is None:
            return entry.get("expected_board")        # older files
        exact = board_index_at.get(round(float(stamp)))
        if exact is not None:
            return exact
        near = [t for t in board_index_at if abs(t - float(stamp)) <= 3.0]
        return board_index_at[min(near, key=lambda t: abs(t - float(stamp)))] if near else None

    def find(entry) -> dict | None:
        phrase = entry["phrase"].lower()
        for reference in references:
            mention = reference["mention"]
            if mention["text"].lower() != phrase:
                continue
            if abs(float(mention["start"]) - float(entry["sentence_time"])) <= tolerance:
                return reference
        return None

    linked = correct_links = should_abstain = correct_abstentions = 0
    wrong: list[dict] = []
    missed: list[dict] = []

    for entry in entries:
        reference = find(entry)
        wanted = expected_index(entry)
        expects_none = (entry.get("expected_board_time") is None
                        and entry.get("expected_board") is None)
        should_abstain += int(expects_none)

        if reference is None:
            # The mention was not detected at all. That is a detection miss,
            # not an abstention, and counting it as one would flatter the
            # resolver for never having looked.
            missed.append({**entry, "reason": "mention not detected"})
            continue

        if not reference.get("resolved"):
            if expects_none:
                correct_abstentions += 1
            else:
                missed.append({**entry, "reason": "left unresolved"})
            continue

        linked += 1
        if expects_none:
            wrong.append({**entry, "got_board": reference["board_index"],
                          "reason": "linked when nothing was captured"})
        elif reference["board_index"] == wanted:
            correct_links += 1
        else:
            wrong.append({**entry, "got_board": reference["board_index"],
                          "reason": "linked to the wrong board"})

    return ReferenceScore(
        n=len(entries), linked=linked, correct_links=correct_links,
        should_abstain=should_abstain, correct_abstentions=correct_abstentions,
        wrong_links=wrong, missed=missed,
    )


def report(score: ReferenceScore, title: str = "CROSS-MODAL REFERENCES") -> str:
    lines = [f"{title}: {score.summary()}", ""]
    lines.append(f"  {score.n} adjudicated mention(s): {score.linked} linked, "
                 f"{score.should_abstain} had no captured referent")
    if score.wrong_links:
        lines.append("")
        lines.append("  wrong links:")
        for entry in score.wrong_links:
            lines.append(f"    {entry['sentence_time']:>5}s {entry['phrase']!r} "
                         f"-> board {entry['got_board']}  ({entry['reason']})")
            if entry.get("note"):
                lines.append(f"          {entry['note']}")
    if score.missed:
        lines.append("")
        lines.append("  missed:")
        for entry in score.missed:
            lines.append(f"    {entry['sentence_time']:>5}s {entry['phrase']!r} "
                         f"({entry['reason']})")
    return "\n".join(lines)


def trust_breakdown(fuse_path: str | Path) -> dict:
    """How the confidence-weighted merge decided, across every board item."""
    fused = json.loads(Path(fuse_path).read_text(encoding="utf-8"))
    counts: dict[str, int] = {}
    supported = 0
    total = 0
    for section in fused.get("sections", []):
        for item in section.get("board_items", []):
            total += 1
            counts[item["trust"]] = counts.get(item["trust"], 0) + 1
            if item.get("transcript_support", 0) > 0:
                supported += 1
    return {
        "board_items": total,
        "trust": counts,
        "with_transcript_support": supported,
        "support_rate": round(supported / max(1, total), 4),
    }
