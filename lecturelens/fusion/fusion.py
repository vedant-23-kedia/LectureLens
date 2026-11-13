"""Merging the two branches into one structure per section.

By this point both branches have said their piece: the speech branch has
sentences tagged with a discourse class, the vision branch has board regions
read by an OCR expert, and the aligner has decided which belong together. What
remains is to put them in one object and to decide, where they disagree, which
to believe.

**The merge is confidence-weighted, and the weighting runs one way.** A board
reading can be confidently wrong - a decoder loop produces fluent LaTeX, a
mis-routed caption produces a plausible equation - and nothing downstream can
tell. The transcript cannot fabricate in the same way: it is what the lecturer
actually said. So low-confidence board text is marked as needing the transcript
to back it up, and `transcript_support` records how much of the reading the
lecturer's own words corroborate.

Support is measured rather than assumed: the share of a board reading's words
that the lecturer spoke near that timestamp. A reading the speech corroborates
is trustworthy even at middling OCR confidence; a reading nobody said aloud,
at low confidence, is probably noise. That is a better test than confidence
alone, because it uses the second modality we went to the trouble of building.

Nothing is discarded here. Off-topic sentences stay, flagged; low-confidence
board items stay, flagged. Phase 6 decides what to show, and it can only make
that decision well if this layer hands it the evidence rather than a verdict.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, asdict, field

log = logging.getLogger(__name__)

_TOKEN = re.compile(r"[A-Za-z][A-Za-z'-]{2,}")

#: Board readings of these kinds are not prose and must not be scored for
#: transcript support - nobody reads a LaTeX fragment aloud.
_NON_PROSE = ("equation", "diagram")


@dataclass
class BoardItem:
    """One board region, as the notes will see it."""

    board_index: int
    region_order: int
    timestamp: float
    label: str
    content: object
    confidence: float
    path: str | None = None
    area_fraction: float = 0.0
    trust: str = "board"                 # "board" | "needs_transcript"
    transcript_support: float = 0.0
    reason: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class FusedSection:
    """A section with both modalities and the links between them."""

    index: int
    start: float
    end: float
    title: str | None = None
    sentences: list[dict] = field(default_factory=list)
    board_items: list[dict] = field(default_factory=list)
    references: list[dict] = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def spoken_vocabulary(sentences, start: float, end: float, window: float) -> set[str]:
    """Words the lecturer said in a window around a board's span."""
    words: set[str] = set()
    for sentence in sentences:
        if sentence["end"] < start - window or sentence["start"] > end + window:
            continue
        words.update(m.group(0).lower() for m in _TOKEN.finditer(sentence["text"]))
    return words


def transcript_support(content, spoken: set[str]) -> float:
    """Share of a board reading's words the lecturer also spoke, in 0..1.

    Returns 0.0 for content that is not prose. LaTeX and image paths have no
    words to corroborate, and scoring them would read as "the transcript does
    not support this equation" when the transcript was never going to.
    """
    if not isinstance(content, str) or not content.strip():
        return 0.0
    tokens = [m.group(0).lower() for m in _TOKEN.finditer(content)]
    if not tokens:
        return 0.0
    return round(sum(1 for t in tokens if t in spoken) / len(tokens), 4)


def merge_board_item(
    region: dict,
    board: dict,
    sentences: list[dict],
    confidence_floor: float,
    window: float,
    support_floor: float,
) -> BoardItem:
    """Decide how far to trust one board reading."""
    label = region.get("used_label") or region.get("routed_label") or "printed"
    content = region.get("content")
    confidence = float(region.get("confidence", 0.0))

    support = 0.0
    if label not in _NON_PROSE:
        spoken = spoken_vocabulary(
            sentences, float(board["timestamp"]), float(board["timestamp"]), window
        )
        support = transcript_support(content, spoken)

    if confidence >= confidence_floor:
        trust, reason = "board", f"OCR confidence {confidence:.2f} is above the floor"
    elif support >= support_floor:
        trust = "board"
        reason = (f"OCR confidence {confidence:.2f} is low but the lecturer said "
                  f"{support:.0%} of these words")
    else:
        trust = "needs_transcript"
        reason = (f"OCR confidence {confidence:.2f} below floor and only "
                  f"{support:.0%} corroborated by speech")

    return BoardItem(
        board_index=board["index"],
        region_order=int(region.get("order", 0)),
        timestamp=float(board["timestamp"]),
        label=label,
        content=content,
        confidence=round(confidence, 4),
        path=region.get("path"),
        area_fraction=float(region.get("area_fraction", 0.0)),
        trust=trust,
        transcript_support=support,
        reason=reason,
    )


def fuse(
    sections: list[dict],
    boards: list[dict],
    tagged_sentences: list[dict],
    alignment,
    resolutions,
    confidence_floor: float = 0.45,
    support_window: float = 60.0,
    support_floor: float = 0.4,
    min_overlap_fraction: float = 0.25,
) -> list[FusedSection]:
    """Build one merged structure per section.

    A board whose span crosses a section boundary is attached to its dominant
    section always, and to the others only when it spent a real share of its
    life there. Without that threshold most boards landed in two or three
    sections apiece - 198 board items from 92 regions on the reference lecture
    - and a reader would meet the same diagram three times under different
    headings.
    """
    boards_by_index = {b["index"]: b for b in boards}
    sentences_by_index = {s["index"]: s for s in tagged_sentences}

    fused: list[FusedSection] = []
    for section in sections:
        start, end = float(section["start"]), float(section["end"])

        spoken = [
            sentences_by_index.get(s.get("index"), s)
            for s in section.get("sentences", [])
        ]
        # Sections carry their own sentence copies from Phase 1; prefer the
        # Phase 4 ones so the discourse labels travel with them.
        spoken = [s for s in spoken if s]

        items: list[BoardItem] = []
        for attachment in alignment.for_section(section["index"]):
            if (not attachment.dominant
                    and attachment.overlap_fraction < min_overlap_fraction):
                continue
            board = boards_by_index.get(attachment.board_index)
            if not board:
                continue
            for region in board.get("regions", []):
                items.append(merge_board_item(
                    region, board, tagged_sentences,
                    confidence_floor, support_window, support_floor,
                ))

        links = [
            r.to_dict() for r in resolutions
            if r.resolved and start <= r.mention.start <= end
        ]

        on_topic = [s for s in spoken if not s.get("off_topic")]
        fused.append(FusedSection(
            index=section["index"], start=start, end=end,
            title=section.get("title"),
            sentences=spoken,
            board_items=[i.to_dict() for i in items],
            references=links,
            stats={
                "sentences": len(spoken),
                "on_topic_sentences": len(on_topic),
                "off_topic_sentences": len(spoken) - len(on_topic),
                "exam_hints": sum(1 for s in spoken if s.get("exam_hint")),
                "board_items": len(items),
                "board_items_needing_transcript": sum(
                    1 for i in items if i.trust == "needs_transcript"
                ),
                "resolved_references": len(links),
                "label_counts": _counts(s.get("label") for s in spoken),
                "board_label_counts": _counts(i.label for i in items),
            },
        ))
    return fused


def _counts(values) -> dict:
    out: dict[str, int] = {}
    for value in values:
        if value:
            out[value] = out.get(value, 0) + 1
    return out
