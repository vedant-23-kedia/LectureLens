"""Tests for punctuation restoration.

The model itself is not loaded here - these cover the label-to-text logic and
the contract that matters downstream: exactly as many words come out as went in,
so the word timeline still lines up one to one.
"""

import pytest

from lecturelens.nlp.punctuation import (
    LABEL_TO_PUNCTUATION,
    Punctuator,
    punctuate,
)
from lecturelens.schema import TimedWord


@pytest.fixture
def punctuator():
    return Punctuator()


def test_labels_cover_the_models_whole_output_space():
    """The model emits exactly these six labels; all must have a rendering."""
    assert set(LABEL_TO_PUNCTUATION) == {"0", ".", ",", "?", "-", ":"}


def test_apply_attaches_punctuation_and_capitalises(punctuator):
    words = ["hello", "everyone", "this", "is", "physics"]
    labels = ["0", ".", "0", "0", "."]
    assert punctuator.apply(words, labels) == [
        "Hello", "everyone.", "This", "is", "physics.",
    ]


def test_apply_preserves_word_count(punctuator):
    words = ["a"] * 50
    labels = ["," ] * 50
    assert len(punctuator.apply(words, labels)) == 50


def test_dash_label_is_dropped_not_rendered(punctuator):
    """A trailing dash on a word adds noise and no boundary information."""
    assert punctuator.apply(["so", "then"], ["-", "."]) == ["So", "then."]


def test_colon_does_not_start_a_new_sentence(punctuator):
    out = punctuator.apply(["note", "this", "formula"], [":", "0", "."])
    assert out == ["Note:", "this", "formula."]


def test_question_mark_starts_a_new_sentence(punctuator):
    out = punctuator.apply(["why", "because", "yes"], ["?", "0", "."])
    assert out == ["Why?", "Because", "yes."]


def test_standalone_i_is_capitalised(punctuator):
    # "and" is the first word, so it is sentence-initial and capitalised too.
    assert punctuator.apply(["and", "i", "think"], ["0", "0", "."]) == [
        "And", "I", "think.",
    ]


def test_standalone_i_is_capitalised_mid_sentence(punctuator):
    out = punctuator.apply(["so", "then", "i", "said"], ["0", "0", "0", "."])
    assert out == ["So", "then", "I", "said."]


def test_trailing_fragment_is_closed(punctuator):
    """A transcript ending mid-sentence must still yield a complete sentence."""
    assert punctuator.apply(["the", "end"], ["0", "0"])[-1] == "end."
    assert punctuator.apply(["the", "end"], ["0", ","])[-1] == "end."


def test_already_capitalised_words_are_left_alone(punctuator):
    assert punctuator.apply(["Snell", "law"], ["0", "."]) == ["Snell", "law."]


# ------------------------------------------------------------------ end to end

def test_punctuate_on_empty_input():
    assert punctuate([]) == ([], False)


def test_punctuate_reports_failure_instead_of_raising(monkeypatch):
    """A broken model must degrade to raw words, never take the pipeline down."""
    def explode(self):
        raise RuntimeError("no model here")

    monkeypatch.setattr(Punctuator, "_load", explode)
    words = [TimedWord(text=t, start=i, end=i + 1) for i, t in enumerate("a b c".split())]

    restored, ok = punctuate(words)
    assert ok is False
    assert restored == ["a", "b", "c"], "must fall back to the original words"


def test_punctuate_preserves_length_so_timings_stay_aligned(monkeypatch):
    words = [TimedWord(text=t, start=i, end=i + 1)
             for i, t in enumerate(["the", "sum", "converges", "now", "differentiate"])]

    monkeypatch.setattr(Punctuator, "_load", lambda self: None)
    monkeypatch.setattr(
        Punctuator, "predict_labels",
        lambda self, w: ["0", "0", ".", "0", "."],
    )

    restored, ok = punctuate(words)
    assert ok is True
    assert len(restored) == len(words), "one word out per word in"
    assert restored == ["The", "sum", "converges.", "Now", "differentiate."]
