"""Resolving what "this formula" refers to on the board.

A lecturer almost never names what they are pointing at. They say "this formula
is very similar to the mirror formula", "as you can see over here", "look at
this diagram" - and the referent is on the board, not in the sentence. A system
that reads the two modalities separately loses the link entirely, and the notes
end up with a paragraph that says "this formula" next to an equation nobody
connected to it.

This module finds those mentions and resolves them to a board region.

**Detection.** Two kinds of mention, because they behave differently:

- *Typed* - a demonstrative with a board-ish head noun: "this formula", "that
  graph", "these equations". The head noun says what kind of thing to look for,
  which is a strong constraint: "this formula" should not resolve to a
  photograph.
- *Untyped* - a locative with no noun at all: "over here", "on the board", "as
  you can see". These carry no type information, so they fall back to whatever
  was most prominent on screen.

Detection is pattern-based over the spoken text rather than a parse. Lecture
ASR output is not well-formed enough for dependency parsing to be reliable -
"the image is laterally inverted shreyas vedantu" is a normal sentence here -
and the constructions being matched are short and fixed.

**Resolution.** Among the regions visible when the sentence was spoken, score
each on three things and take the best:

- does its class match the mention's type ("formula" wants an equation),
- how close in time it is to the mention,
- how much of the board it occupies, as a proxy for what a listener's eye would
  land on.

A mention that resolves to nothing stays unresolved. That is a real outcome -
the lecturer may be pointing at something the keyframe sampler never captured -
and recording it honestly is what makes the resolution rate measurable.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, asdict, field

log = logging.getLogger(__name__)

#: Head nouns that mean "something on the board", grouped by the region class
#: they should prefer. The grouping is what stops "this formula" resolving to a
#: photograph that happened to be larger.
TYPE_NOUNS: dict[str, tuple[str, ...]] = {
    "equation": (
        "formula", "equation", "expression", "relation", "identity",
        "derivation", "result", "integral", "derivative",
    ),
    "diagram": (
        "diagram", "figure", "graph", "sketch", "drawing", "picture", "image",
        "curve", "plot", "ray diagram", "circuit",
    ),
    # "point" and "line" are deliberately absent. Both are ordinary lecture
    # vocabulary rather than references to the board - "this point" is usually
    # an argument and "this line" a line of reasoning - and including them
    # produced more false mentions than real ones.
    "printed": (
        "definition", "statement", "table", "list", "slide", "heading",
        "rule", "law",
    ),
}

#: Determiners that make a noun phrase deictic. "the formula" is usually
#: anaphoric to something already said; "this formula" points at the board.
_DEMONSTRATIVE = r"(?:this|that|these|those)"

#: Words that may not sit between the determiner and the head noun. A verb or
#: an article there means the determiner is the subject, not a modifier of the
#: noun, so the phrase is not deictic.
_STOP = "|".join((
    "is", "are", "was", "were", "be", "being", "been",
    "the", "a", "an", "of", "in", "on", "to", "for", "and", "or",
    "gives", "give", "means", "says", "shows", "has", "have",
))

#: Locative mentions with no head noun. They point without naming.
_UNTYPED_PATTERNS = (
    r"\bover here\b",
    r"\blook (?:at this|here|over here)\b",
    r"\bas (?:you can see|written|shown|drawn)\b",
    r"\bon the board\b",
    r"\bright here\b",
    r"\bhere on the\b",
    r"\bshown (?:here|above|below)\b",
)


def _noun_pattern() -> re.Pattern:
    nouns = sorted(
        (noun for nouns in TYPE_NOUNS.values() for noun in nouns),
        key=len, reverse=True,
    )
    joined = "|".join(re.escape(noun) for noun in nouns)
    # Up to two modifiers between the determiner and the noun, for "this
    # particular formula" or "that second diagram" - but they must be
    # modifiers. Allowing any word turned "this is the point" into a mention,
    # because "is the" filled the gap: that sentence defines a point, it does
    # not point at the board.
    gap = rf"(?:(?!(?:{_STOP})\b)\w+\s+){{0,2}}?"
    return re.compile(
        rf"\b{_DEMONSTRATIVE}\s+{gap}({joined})s?\b",
        re.IGNORECASE,
    )


_TYPED = _noun_pattern()
_UNTYPED = re.compile("|".join(_UNTYPED_PATTERNS), re.IGNORECASE)

_PREFERRED_CLASS = {
    noun: label for label, nouns in TYPE_NOUNS.items() for noun in nouns
}


@dataclass
class Mention:
    """A deictic phrase in one sentence that points at the board."""

    sentence_index: int
    start: float                 # seconds, the sentence's start
    end: float
    text: str                    # the phrase itself, as spoken
    kind: str                    # "typed" | "untyped"
    preferred_class: str | None  # equation / diagram / printed, or None
    span: tuple[int, int]        # character span within the sentence
    sentence_text: str = ""      # what was being said, for topical relevance

    def to_dict(self) -> dict:
        data = asdict(self)
        data["span"] = list(self.span)
        return data


@dataclass
class Resolution:
    """A mention and the board region it was resolved to, if any."""

    mention: Mention
    board_index: int | None = None
    region_order: int | None = None
    region_path: str | None = None
    region_label: str | None = None
    score: float = 0.0
    #: How many regions were on screen and competed for this mention. A link
    #: picked from three candidates is evidence; one picked from thirty is
    #: barely better than naming the biggest thing on the board, and the
    #: difference is invisible in the score alone.
    candidates: int = 0
    #: Share of the spoken content words that appear anywhere on the chosen
    #: board; -1.0 when the board carries no readable words to judge against.
    relevance: float = -1.0
    reasons: list[str] = field(default_factory=list)

    @property
    def resolved(self) -> bool:
        return self.board_index is not None

    def to_dict(self) -> dict:
        data = asdict(self)
        data["mention"] = self.mention.to_dict()
        data["resolved"] = self.resolved
        return data


def find_mentions(sentences, phrases: list[str] | None = None) -> list[Mention]:
    """Every deictic board reference across a list of Sentence objects.

    `phrases` adds extra untyped patterns from config without touching code.
    """
    extra = None
    if phrases:
        extra = re.compile(
            "|".join(re.escape(p) for p in phrases), re.IGNORECASE
        )

    mentions: list[Mention] = []
    for sentence in sentences:
        text = sentence.text
        seen: list[tuple[int, int]] = []

        for match in _TYPED.finditer(text):
            noun = match.group(1).lower()
            seen.append(match.span())
            mentions.append(Mention(
                sentence_index=sentence.index,
                start=sentence.start, end=sentence.end,
                text=match.group(0), kind="typed",
                preferred_class=_PREFERRED_CLASS.get(noun),
                span=match.span(), sentence_text=text,
            ))

        for pattern in (p for p in (_UNTYPED, extra) if p is not None):
            for match in pattern.finditer(text):
                # Skip anything overlapping a mention already found: "look at
                # this diagram" is one reference, not two. The test has to be
                # overlap, not containment - "look at this" starts before
                # "this diagram" begins, so a containment check let both
                # through and double-counted the reference.
                if any(match.start() < e and s < match.end() for s, e in seen):
                    continue
                seen.append(match.span())
                mentions.append(Mention(
                    sentence_index=sentence.index,
                    start=sentence.start, end=sentence.end,
                    text=match.group(0), kind="untyped",
                    preferred_class=None, span=match.span(),
                    sentence_text=text,
                ))

    mentions.sort(key=lambda m: (m.sentence_index, m.span[0]))
    return mentions


def visible_regions(
    boards: list[dict], at: float, tolerance: float,
    max_lookback: float | None = None,
) -> list[dict]:
    """Regions on screen when `at` was spoken.

    A board's visible span runs from the previous keyframe to its own, because
    Phase 2 saves the frame *just before* each change - the moment that state
    is most complete. Treating the keyframe time as an instant would miss every
    reference made while the board was being written, which is most of them.
    """
    spans = board_spans(boards, max_lookback=max_lookback)
    visible: list[dict] = []
    for board, (span_start, span_end) in zip(boards, spans):
        if span_start - tolerance <= at <= span_end + tolerance:
            for region in board.get("regions", []):
                visible.append({
                    **region,
                    "board_text": board_text(board),
                    "board_index": board["index"],
                    "board_timestamp": board["timestamp"],
                    "span_start": span_start,
                    "span_end": span_end,
                })
    return visible


def board_spans(
    boards: list[dict], max_lookback: float | None = None
) -> list[tuple[float, float]]:
    """(start, end) of each board state's time on screen.

    `max_lookback` caps how far back a snapshot is taken to represent. The
    saved frame is the state at the *end* of its span, so on a long span the
    attributed image can be a different slide entirely from what was on screen
    earlier: on the reference lecture, board 16 spans 722-896s and its image is
    the outro card, so a mention at 762s resolved to an outro while the
    lecturer was discussing the lens formula. Capping the lookback means a
    sparsely sampled stretch yields no candidate rather than a confident wrong
    one - the referent genuinely was not captured, and saying so is the honest
    answer.
    """
    spans: list[tuple[float, float]] = []
    previous = 0.0
    for board in boards:
        timestamp = float(board["timestamp"])
        start = previous
        if max_lookback is not None:
            start = max(start, timestamp - max_lookback)
        spans.append((start, timestamp))
        previous = timestamp
    return spans


#: Words too common to carry topic. Kept small deliberately: a long stop list
#: starts removing the subject vocabulary this measure depends on.
_STOPWORDS = frozenset("""
a an the this that these those and or but if then so because of in on at to for
with from by as is are was were be been being it its we you they he she i me my
our your their there here what which who how when where why not no yes do does
did done have has had can could will would shall should may might must now just
very much more most some any all both each other same than too also only out up
down over under again further once about into through during before after above
below very own such nor own s t don now
""".split())

_WORD = re.compile(r"[A-Za-z][A-Za-z'-]{2,}")

#: Readable words a board needs before its vocabulary is evidence of topic.
_MIN_BOARD_WORDS = 5


def content_words(text: str) -> set[str]:
    """Topic-bearing words of a phrase, lowercased."""
    return {
        w.group(0).lower() for w in _WORD.finditer(text or "")
    } - _STOPWORDS


def board_text(board: dict) -> str:
    """Everything readable on a board, across all its regions.

    Relevance is judged against the whole board rather than the candidate
    region because that is the question the failures actually pose: not "is
    this the right region" but "is the lecturer even talking about this
    board". A region holding only LaTeX has no words to match, while the
    heading beside it does.
    """
    parts: list[str] = []
    for region in board.get("regions", []):
        content = region.get("content")
        if isinstance(content, str) and content.strip():
            parts.append(content)
        labels = (region.get("meta") or {}).get("label_text", "")
        if labels:
            parts.append(labels)
    return " ".join(parts)


def topical_relevance(mention: Mention, text: str) -> float:
    """0..1 overlap between what was being said and what is on the board.

    The signal the resolver was missing. "This formula", spoken over
    "mu 2 by v minus mu 1 by u", resolved to a slide reading "Apparent Depth &
    Apparent Height" - plausible on class, timing and confidence, and about a
    different subject entirely. Nothing in the scorer looked at what the words
    meant.

    Returns -1.0 when the board has no readable words at all, meaning "no
    evidence" rather than "no relevance": a pure diagram cannot be judged this
    way and must not be penalised for it.
    """
    spoken = content_words(mention.sentence_text)
    written = content_words(text)
    # A board has to carry enough readable words before its vocabulary means
    # anything. On a digital handwriting board PaddleOCR recovers a handful of
    # stray characters - "a", "O", "4" - and judging topic from those is noise
    # dressed as evidence: measured on the Khan lecture it declined nine of
    # thirteen mentions, not because the lecturer had moved on but because the
    # board could not be read. Too little text is "cannot judge", which is what
    # -1.0 means, and is treated as no evidence either way.
    if not spoken or len(written) < _MIN_BOARD_WORDS:
        return -1.0
    return len(spoken & written) / len(spoken)


def score_candidate(mention: Mention, region: dict, tolerance: float) -> tuple[float, list[str]]:
    """How well this region answers this mention, in 0..1, with reasons.

    The score is normalised by what this *kind* of mention can achieve, so one
    floor serves both. An untyped mention has no head noun and so cannot earn
    the class points at all; scoring it on the same raw scale capped it at 0.5
    and a single floor then rejected almost every untyped link - on the Khan
    lecture, 14 of 15 - for the sole reason that the lecturer said "over here"
    instead of "over here in this diagram".
    """
    reasons: list[str] = []
    score = 0.0
    achievable = 0.3 + 0.2            # proximity + prominence

    label = region.get("used_label") or region.get("label")
    if mention.preferred_class:
        achievable += 0.5
        if label == mention.preferred_class:
            score += 0.5
            reasons.append(f"class matches '{mention.preferred_class}'")
        else:
            # Not disqualifying: the router is wrong often enough that a hard
            # filter would lose correct links. It just has to win on the rest.
            score -= 0.15
            reasons.append(f"class {label} != '{mention.preferred_class}'")

    # Proximity, measured to the span the board was on screen - but decaying
    # towards the start of that span. The saved frame is the state at the
    # *end* of its span, when the board is fullest, so content visible then
    # may not have been written yet when the span began. A flat score across
    # the span ignored that and linked "this formula" to a slide that had not
    # appeared yet: on the reference lecture, two of five typed mentions
    # resolved to the glass-slab formula while the lecturer was still on
    # refraction at a spherical surface.
    span_start = region.get("span_start", region.get("board_timestamp", 0.0))
    span_end = region.get("span_end", region.get("board_timestamp", 0.0))
    if span_start <= mention.start <= span_end:
        span = max(1e-6, span_end - span_start)
        freshness = (mention.start - span_start) / span      # 0 at start, 1 at keyframe
        score += 0.3 * (0.5 + 0.5 * freshness)
        reasons.append(
            "spoken while this board was up"
            + ("" if freshness > 0.5 else ", but early in its span")
        )
    else:
        gap = min(abs(mention.start - span_start), abs(mention.start - span_end))
        if tolerance > 0:
            score += 0.3 * max(0.0, 1.0 - gap / tolerance)
        reasons.append(f"{gap:.0f}s outside this board's span")

    # Prominence: a bigger region is likelier to be the thing being pointed at.
    area = float(region.get("area_fraction", 0.0))
    score += 0.2 * min(1.0, area / 0.25)
    if area >= 0.25:
        reasons.append("occupies much of the board")

    # How much the reading itself is worth linking to. A region whose OCR
    # collapsed is still a region, and on the reference lecture "this formula"
    # resolved to a degenerate pix2tex string - a link that is technically
    # resolved and useless to a reader. Confidence is already a measured
    # quantity by this point (latex_plausibility penalises decoder loops), so
    # a bad reading should lose to a good one on the same board.
    achievable += 0.15
    confidence = float(region.get("confidence", 0.0))
    score += 0.15 * confidence
    if confidence < 0.4:
        reasons.append(f"low-confidence reading ({confidence:.2f})")

    # Is the lecturer even talking about this board? Everything above is
    # circumstantial - class, timing, size, legibility - and a wrong board can
    # satisfy all four. Skipped when the board has no words to judge, so a
    # diagram is not punished for being a diagram.
    relevance = topical_relevance(mention, region.get("board_text", ""))
    if relevance >= 0:
        achievable += 0.25
        score += 0.25 * relevance
        if relevance == 0:
            reasons.append("nothing on this board matches what was said")
        elif relevance >= 0.2:
            reasons.append(f"{relevance:.0%} of the spoken words are on this board")

    return max(0.0, min(1.0, score / achievable)), reasons


def resolve_mentions(
    mentions: list[Mention],
    boards: list[dict],
    tolerance: float = 15.0,
    min_score: float = 0.35,
    max_lookback: float | None = 60.0,
    min_relevance: float = 0.15,
) -> list[Resolution]:
    """Link each mention to its best board region, or leave it unresolved.

    Two gates, and they test different things. `min_score` asks whether the
    best candidate is any good; `min_relevance` asks whether the lecturer is
    talking about that board at all.

    The second gate exists because the first cannot do its job. Measured over
    ten adjudicated mentions, the blended score does not separate good links
    from bad - a wrong link scored 0.691 against a correct one at 0.667 -
    because class, timing, size and legibility are all satisfied by the wrong
    board. Topical overlap separates them cleanly: correct links scored 0.17 to
    0.54, and every link that should have been declined scored 0.12 or less.
    Raising `min_score` into that overlap would have thrown away more correct
    links than wrong ones.

    Boards with no readable words are exempt: a pure diagram has nothing to
    match and must not be declined for it.
    """
    resolutions: list[Resolution] = []
    for mention in mentions:
        candidates = visible_regions(
            boards, mention.start, tolerance, max_lookback=max_lookback
        )
        best: Resolution = Resolution(mention=mention, candidates=len(candidates))
        for region in candidates:
            score, reasons = score_candidate(mention, region, tolerance)
            if score > best.score:
                best = Resolution(
                    mention=mention,
                    board_index=region["board_index"],
                    region_order=region.get("order"),
                    region_path=region.get("path"),
                    region_label=region.get("used_label") or region.get("label"),
                    score=round(score, 4),
                    candidates=len(candidates),
                    relevance=round(
                        topical_relevance(mention, region.get("board_text", "")), 4
                    ),
                    reasons=reasons,
                )

        if best.resolved and 0.0 <= best.relevance < min_relevance:
            best = Resolution(
                mention=mention, score=best.score, candidates=len(candidates),
                relevance=best.relevance,
                reasons=[
                    f"only {best.relevance:.0%} of the spoken words appear on the "
                    "best board; the lecturer is talking about something else"
                ],
            )
        elif best.score < min_score:
            # Below the floor the link is a guess, and a wrong link is worse
            # than none: it puts an unrelated equation next to a paragraph and
            # looks deliberate.
            best = Resolution(mention=mention, score=round(best.score, 4),
                              candidates=len(candidates),
                              reasons=["no candidate above the score floor"])
        resolutions.append(best)
    return resolutions


def resolve_from_config(sentences, boards, config) -> list[Resolution]:
    """`find_mentions` + `resolve_mentions` with config-supplied settings."""
    mentions = find_mentions(
        sentences, phrases=config.get("fusion.deictic_phrases", None)
    )
    return resolve_mentions(
        mentions, boards,
        tolerance=config.get("fusion.align_tolerance_seconds", 15.0),
        min_score=config.get("fusion.min_reference_score", 0.35),
        max_lookback=config.get("fusion.board_max_lookback_seconds", 60.0),
        min_relevance=config.get("fusion.min_reference_relevance", 0.15),
    )
