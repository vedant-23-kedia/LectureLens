"""Attaching board content to the part of the lecture it belongs to.

The two branches produce timelines of different shapes. Speech gives sentences
grouped into topic sections; vision gives board states, each one a snapshot of
what was on screen at a moment. Phase 5 has to put them in the same structure,
and the join is time.

The subtlety is what a board's timestamp *means*. Phase 2 saves the frame just
before each change, because that is when the board is most complete - so the
timestamp is when that state ended, not when it began. The content accumulated
over the whole interval since the previous change. Treating the timestamp as an
instant would attach a board to whatever section happened to contain its final
moment, which for a board written across a section boundary is the wrong one.

So a board is placed by its **span**, and a span can overlap several sections.
That is not a problem to be resolved away: a derivation written over two
minutes genuinely belongs to both sections it spans, and the overlap fraction
is recorded so a caller can take the dominant one or keep both.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, asdict, field

from lecturelens.nlp.cross_modal_refs import board_spans

log = logging.getLogger(__name__)


@dataclass
class Attachment:
    """One board state attached to one section, with how much they overlap."""

    board_index: int
    section_index: int
    board_start: float
    board_end: float
    overlap_seconds: float
    overlap_fraction: float      # of the board's own span
    dominant: bool = False       # the section this board belongs to most

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class AlignmentResult:
    attachments: list[Attachment] = field(default_factory=list)
    unattached_boards: list[int] = field(default_factory=list)
    empty_sections: list[int] = field(default_factory=list)

    def for_section(self, index: int) -> list[Attachment]:
        return [a for a in self.attachments if a.section_index == index]

    def to_dict(self) -> dict:
        return {
            "attachments": [a.to_dict() for a in self.attachments],
            "unattached_boards": self.unattached_boards,
            "empty_sections": self.empty_sections,
        }


def overlap(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    """Seconds two intervals share. Zero when they do not touch."""
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def align(
    sections: list[dict],
    boards: list[dict],
    tolerance: float = 15.0,
    max_lookback: float | None = 60.0,
) -> AlignmentResult:
    """Attach every board state to the section(s) its span overlaps.

    `tolerance` widens a board's span on both sides, because a lecturer often
    writes slightly before or after saying the matching words, and a board that
    lands a few seconds outside a boundary should still reach the section it
    was written for.

    `max_lookback` caps how far back the snapshot speaks for, exactly as in
    reference resolution - and for the same reason. Without it the first board
    of a sparsely sampled lecture has a span reaching back to zero and lands in
    every early section, so no board is ever reported unattached and the
    coverage number means nothing.
    """
    spans = board_spans(boards, max_lookback=max_lookback)
    result = AlignmentResult()

    for board, (span_start, span_end) in zip(boards, spans):
        widened_start = span_start - tolerance
        widened_end = span_end + tolerance
        span_length = max(1e-6, span_end - span_start)

        found: list[Attachment] = []
        for section in sections:
            shared = overlap(
                widened_start, widened_end,
                float(section["start"]), float(section["end"]),
            )
            if shared <= 0:
                continue
            found.append(Attachment(
                board_index=board["index"],
                section_index=section["index"],
                board_start=span_start,
                board_end=span_end,
                overlap_seconds=round(shared, 3),
                overlap_fraction=round(min(1.0, shared / span_length), 4),
            ))

        if not found:
            result.unattached_boards.append(board["index"])
            continue
        best = max(found, key=lambda a: a.overlap_seconds)
        best.dominant = True
        result.attachments.extend(found)

    attached_sections = {a.section_index for a in result.attachments}
    result.empty_sections = [
        s["index"] for s in sections if s["index"] not in attached_sections
    ]

    log.info(
        "align: %d board(s) -> %d attachment(s) across %d section(s); "
        "%d board(s) unattached, %d section(s) with no board",
        len(boards), len(result.attachments), len(attached_sections),
        len(result.unattached_boards), len(result.empty_sections),
    )
    return result


def coverage(result: AlignmentResult, sections: list[dict], boards: list[dict]) -> dict:
    """How much of the lecture the two branches actually agree about.

    The headline number for Phase 5: a section with no board and a board with
    no section are both places where fusion has nothing to fuse, and knowing
    how often that happens matters more than any single alignment.
    """
    sections_with_board = len({a.section_index for a in result.attachments})
    boards_attached = len({a.board_index for a in result.attachments})
    return {
        "sections": len(sections),
        "boards": len(boards),
        "sections_with_board": sections_with_board,
        "section_coverage": round(sections_with_board / max(1, len(sections)), 4),
        "boards_attached": boards_attached,
        "board_coverage": round(boards_attached / max(1, len(boards)), 4),
        "mean_boards_per_section": round(
            len(result.attachments) / max(1, len(sections)), 2
        ),
        "multi_section_boards": len([
            index for index in {a.board_index for a in result.attachments}
            if len([a for a in result.attachments if a.board_index == index]) > 1
        ]),
    }
