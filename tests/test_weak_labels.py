"""Tests for the weak labelling functions that bootstrap discourse labels.

These rules stand in for the LLM bootstrapping the brief describes, so they
carry the same risk: they produce the training set, and a rule that fires too
eagerly poisons it without ever failing. The tests therefore check both that
each rule catches what it should and that it stays quiet otherwise.

The sentences are drawn from the kind of speech the reference lectures actually
contain, ASR slips included.
"""

from __future__ import annotations

import pytest

from lecturelens.nlp.weak_labels import (
    LABELS,
    RULE_SETS,
    RULE_WEIGHTS,
    label_sentences,
    vote,
    weak_label,
)
from lecturelens.schema import Sentence


def sentence(text: str, index: int = 0) -> Sentence:
    return Sentence(text=text, start=float(index), end=float(index + 1), index=index)


# ------------------------------------------------------------------- coverage

def test_every_label_has_rules_and_a_weight():
    assert set(RULE_SETS) == set(LABELS)
    assert set(RULE_WEIGHTS) == set(LABELS)


@pytest.mark.parametrize("text,expected", [
    ("The ratio of the sine of the angles is called the refractive index.", "definition"),
    ("This phenomenon is known as total internal reflection.", "definition"),
    ("Dispersion refers to the splitting of white light.", "definition"),
    ("For example, a magnifying glass is a convex lens.", "example"),
    ("Let's take a mirror of focal length ten centimetres.", "example"),
    ("Suppose we place the object at twice the focal length.", "example"),
    ("Substituting that into the mirror formula, we get the image distance.", "derivation"),
    ("Therefore the magnification comes out to be minus two.", "derivation"),
    ("Rearranging, one by v plus one by u equals one by f.", "derivation"),
    ("This is very important for JEE and NEET.", "exam_hint"),
    ("Remember this, it is frequently asked in boards.", "exam_hint"),
    ("Make sure you keep in mind the sign convention.", "exam_hint"),
    ("Do subscribe to the channel and comment below.", "off_topic"),
    ("Hello everyone, welcome back to the channel.", "off_topic"),
    ("Thank you so much for watching, see you next time.", "off_topic"),
])
def test_rules_catch_the_phrasing_they_are_for(text, expected):
    label, agreement, rules = weak_label(text)
    assert label == expected, f"{text!r} -> {label} ({rules})"
    assert agreement > 0


# ---------------------------------------------------------------- abstaining

@pytest.mark.parametrize("text", [
    "The light ray comes in at this angle and goes out at that angle.",
    "Now look at the board carefully.",
    "We have two mirrors facing each other.",
    "This is the object and this is the image.",
])
def test_ordinary_explanation_is_left_unlabelled(text):
    """Most lecture speech belongs to none of the five classes.

    Forcing it into one would poison the training set, so the labelling
    functions abstain rather than guess - which is the whole point of weak
    supervision as opposed to a default label.
    """
    label, agreement, _ = weak_label(text)
    assert label is None
    assert agreement == 0.0


@pytest.mark.parametrize("text", [
    "Now look at the board carefully.",
    "I have written it on the board here.",
    "Let me clean the board first.",
    "As you can see on the board, the ray bends.",
])
def test_the_physical_board_is_not_an_exam_hint(text):
    """"boards" is the Indian school-leaving exam; "board" is furniture.

    Matching the singular labelled every "look at the board" as an exam hint -
    the single most common noun in a corpus of lectures delivered at a board,
    which would have swamped the class with the one phrase that carries no
    information about it.
    """
    assert weak_label(text)[0] != "exam_hint"


def test_the_exam_sense_of_boards_still_fires():
    assert weak_label("This is important for your boards.")[0] == "exam_hint"
    assert weak_label("It came in the board exam last year.")[0] == "exam_hint"


def test_a_default_can_be_supplied_when_nothing_fires():
    label, _, _ = weak_label("Now look at the board.", default="explanation")
    assert label == "explanation"


def test_empty_text_abstains():
    assert weak_label("")[0] is None


# ------------------------------------------------------------------- conflicts

def test_an_exam_hint_outvotes_a_passing_like():
    """"like" is an example cue and also an everyday filler.

    Rule weights exist for exactly this: an exam hint is signalled by
    unmistakable phrasing, so it should win when a weaker rule also fires.
    """
    text = "This is important for the exam, like the question asked last year."
    label, _, _ = weak_label(text)
    assert label == "exam_hint"


def test_agreement_is_the_winner_s_share():
    label, agreement, _ = weak_label("For example, substituting gives us the answer.")
    assert 0.0 < agreement <= 1.0
    # Two classes fired, so neither should look unanimous.
    assert agreement < 1.0


def test_an_unopposed_rule_is_unanimous():
    _, agreement, _ = weak_label("Do subscribe to the channel.")
    assert agreement == pytest.approx(1.0)


def test_vote_reports_every_rule_that_fired():
    votes = vote("For example, therefore we get the answer.")
    assert {v.label for v in votes} >= {"example", "derivation"}
    assert all(v.rule for v in votes)


# ----------------------------------------------------------------- the corpus

def test_label_sentences_keeps_timings_and_index():
    rows = label_sentences([
        sentence("For example, a convex lens converges light.", 0),
        sentence("Now watch what happens.", 1),
    ])
    assert [r["index"] for r in rows] == [0, 1]
    assert rows[0]["weak_label"] == "example"
    assert rows[1]["weak_label"] is None
    assert rows[0]["start"] == 0.0 and rows[0]["end"] == 1.0


def test_min_agreement_discards_contested_labels():
    """A contested sentence is a worse training example than none at all."""
    contested = "For example, therefore substituting gives us the answer."
    loose = label_sentences([sentence(contested)], min_agreement=0.0)
    strict = label_sentences([sentence(contested)], min_agreement=0.99)
    assert loose[0]["weak_label"] is not None
    assert strict[0]["weak_label"] is None


def test_rules_that_fired_are_recorded_for_audit():
    """A wrong label must be traceable to the rule that caused it.

    That traceability is the main advantage these rules have over LLM
    bootstrapping, so it is worth a test.
    """
    rows = label_sentences([sentence("This is important for JEE.")])
    assert rows[0]["rules"], "the firing rule must be recorded"


def test_label_sentences_on_an_empty_corpus():
    assert label_sentences([]) == []
