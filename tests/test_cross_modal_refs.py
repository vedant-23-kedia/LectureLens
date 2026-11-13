"""Tests for cross-modal reference resolution.

The risk here is not failing to resolve - it is resolving confidently to the
wrong thing. A link is rendered next to a paragraph as though someone checked
it, so a wrong one is worse than none. Most of these tests are therefore about
what the resolver declines to do.
"""

from __future__ import annotations

import pytest

from lecturelens.nlp.cross_modal_refs import (
    Mention,
    board_spans,
    find_mentions,
    resolve_mentions,
    score_candidate,
    visible_regions,
)
from lecturelens.schema import Sentence


def sentence(text: str, start: float = 100.0, index: int = 0) -> Sentence:
    return Sentence(text=text, start=start, end=start + 5, index=index)


def region(order=0, label="equation", area=0.3, confidence=0.8):
    return {"order": order, "used_label": label, "area_fraction": area,
            "confidence": confidence, "path": f"r{order}.png"}


def board(index=0, timestamp=100.0, regions=None):
    return {"index": index, "timestamp": timestamp,
            "regions": regions if regions is not None else [region()]}


# ------------------------------------------------------------------ detection

@pytest.mark.parametrize("text,expected", [
    ("Notice this formula is very similar to the mirror formula.", "equation"),
    ("Look at that equation on the left.", "equation"),
    ("As you can see in this diagram, the rays converge.", "diagram"),
    ("That graph shows the limit clearly.", "diagram"),
    ("Remember this definition for the exam.", "printed"),
])
def test_typed_mentions_carry_a_preferred_class(text, expected):
    mentions = find_mentions([sentence(text)])
    typed = [m for m in mentions if m.kind == "typed"]
    assert typed, text
    assert typed[0].preferred_class == expected


def test_modifiers_between_determiner_and_noun_are_allowed():
    mentions = find_mentions([sentence("Look at this particular formula here.")])
    assert any(m.kind == "typed" and m.preferred_class == "equation"
               for m in mentions)


@pytest.mark.parametrize("text", [
    "And then let's say this is the point x is equal to 1.",
    "This is the formula we derived last week.",
    "That is the diagram I meant.",
])
def test_a_determiner_followed_by_a_verb_is_not_deictic(text):
    """"this is the point" defines a point; it does not point at the board.

    Allowing any word between the determiner and the noun let "is the" fill
    the gap and turned ordinary copular sentences into board references.
    """
    assert not [m for m in find_mentions([sentence(text)]) if m.kind == "typed"]


def test_untyped_locatives_are_found_without_a_class():
    mentions = find_mentions([sentence("As you can see over here, it bends.")])
    assert mentions
    assert all(m.preferred_class is None for m in mentions)
    assert all(m.kind == "untyped" for m in mentions)


def test_a_typed_mention_is_not_double_counted_as_untyped():
    """"look at this diagram" is one reference, not two."""
    mentions = find_mentions([sentence("Look at this diagram carefully.")])
    assert len(mentions) == 1
    assert mentions[0].kind == "typed"


def test_ordinary_sentences_produce_no_mentions():
    for text in ("The refractive index of glass is about 1.5.",
                 "We now move on to lenses.",
                 "Therefore the magnification is minus two."):
        assert find_mentions([sentence(text)]) == []


def test_extra_phrases_come_from_config():
    mentions = find_mentions([sentence("Check the screen now.")],
                             phrases=["the screen"])
    assert mentions and mentions[0].kind == "untyped"


# ---------------------------------------------------------------------- spans

def test_a_board_span_ends_at_its_keyframe():
    """Phase 2 saves the frame just before a change, so it is the END state."""
    spans = board_spans([board(0, 10.0), board(1, 50.0)], max_lookback=None)
    assert spans == [(0.0, 10.0), (10.0, 50.0)]


def test_lookback_caps_how_far_back_a_snapshot_speaks_for():
    """A long span's image can be a different slide from what was on screen.

    Board 16 of the reference lecture spans 722-896s and its image is the
    outro card; without a cap, a mention at 762s resolved to an outro while
    the lecturer discussed the lens formula.
    """
    spans = board_spans([board(0, 100.0), board(1, 400.0)], max_lookback=60.0)
    assert spans[1] == (340.0, 400.0)


def test_visible_regions_respects_the_span():
    boards = [board(0, 100.0), board(1, 200.0)]
    assert {r["board_index"] for r in visible_regions(boards, 150.0, 0.0,
                                                      max_lookback=None)} == {1}


def test_nothing_is_visible_long_before_any_board():
    boards = [board(0, 500.0)]
    assert visible_regions(boards, 10.0, 5.0, max_lookback=60.0) == []


# -------------------------------------------------------------------- scoring

def test_a_matching_class_outscores_a_mismatched_one():
    mention = Mention(0, 100.0, 105.0, "this formula", "typed", "equation", (0, 12))
    match, _ = score_candidate(mention, {**region(label="equation"),
                                         "span_start": 90, "span_end": 100}, 15.0)
    other, _ = score_candidate(mention, {**region(label="diagram"),
                                         "span_start": 90, "span_end": 100}, 15.0)
    assert match > other


def test_a_confident_reading_outscores_a_collapsed_one():
    """A region whose OCR collapsed is resolvable and useless to a reader."""
    mention = Mention(0, 100.0, 105.0, "this formula", "typed", "equation", (0, 12))
    good, _ = score_candidate(mention, {**region(confidence=0.9),
                                        "span_start": 90, "span_end": 100}, 15.0)
    bad, _ = score_candidate(mention, {**region(confidence=0.05),
                                       "span_start": 90, "span_end": 100}, 15.0)
    assert good > bad


def test_scores_are_comparable_across_mention_kinds():
    """An untyped mention cannot earn the class points, so it is normalised.

    On a raw scale it caps at half a typed mention's score, and one floor then
    rejected almost every untyped link for no reason but its phrasing.
    """
    candidate = {**region(label="equation", area=0.4, confidence=0.9),
                 "span_start": 90, "span_end": 100}
    typed = Mention(0, 100.0, 105.0, "this formula", "typed", "equation", (0, 12))
    untyped = Mention(0, 100.0, 105.0, "over here", "untyped", None, (0, 9))
    typed_score, _ = score_candidate(typed, candidate, 15.0)
    untyped_score, _ = score_candidate(untyped, candidate, 15.0)
    assert untyped_score > 0.5
    assert abs(typed_score - untyped_score) < 0.35


def test_every_score_is_a_fraction():
    mention = Mention(0, 100.0, 105.0, "this formula", "typed", "equation", (0, 12))
    for area in (0.0, 0.5, 1.0):
        for confidence in (0.0, 1.0):
            score, _ = score_candidate(
                mention,
                {**region(area=area, confidence=confidence),
                 "span_start": 90, "span_end": 100},
                15.0,
            )
            assert 0.0 <= score <= 1.0


# ----------------------------------------------------------------- resolution

def test_a_mention_resolves_to_the_visible_board():
    mentions = find_mentions([sentence("Notice this formula here.", start=95.0)])
    resolutions = resolve_mentions(mentions, [board(0, 100.0)], tolerance=15.0)
    assert resolutions[0].resolved
    assert resolutions[0].board_index == 0


def test_a_mention_with_nothing_on_screen_stays_unresolved():
    """Abstention is a real answer: the referent may never have been captured."""
    mentions = find_mentions([sentence("Notice this formula here.", start=5.0)])
    resolutions = resolve_mentions(mentions, [board(0, 900.0)], tolerance=5.0)
    assert not resolutions[0].resolved
    assert resolutions[0].reasons


def test_the_score_floor_rejects_weak_links():
    mentions = find_mentions([sentence("Notice this formula here.", start=95.0)])
    strict = resolve_mentions(mentions, [board(0, 100.0)], min_score=0.99)
    assert not strict[0].resolved


def test_candidate_count_is_recorded():
    """A link picked from thirty candidates is weaker evidence than one of three."""
    boards = [board(0, 100.0, [region(i) for i in range(7)])]
    mentions = find_mentions([sentence("Notice this formula here.", start=95.0)])
    assert resolve_mentions(mentions, boards, tolerance=15.0)[0].candidates == 7


def test_resolutions_are_json_friendly():
    import json

    mentions = find_mentions([sentence("Notice this formula here.", start=95.0)])
    for resolution in resolve_mentions(mentions, [board(0, 100.0)]):
        json.dumps(resolution.to_dict())


def test_no_mentions_means_no_resolutions():
    assert resolve_mentions([], [board()]) == []
