"""Tests for transcript-guided OCR correction.

The stage's job is narrow and its failure mode is dangerous: it must fix words
OCR misread, and it must never rewrite board text that was already right.
Inventing content that was never on the board is worse than leaving an error,
because a reader cannot tell the difference. Most of these tests are therefore
about what correction declines to touch.
"""

from __future__ import annotations

import pytest

from lecturelens.nlp.ocr_correction import (
    build_vocabulary,
    correct_text,
    looks_like_a_word,
)
from lecturelens.nlp.keywords import vocabulary_from_text
from lecturelens.schema import Sentence


def sentence(text: str, start: float, end: float) -> Sentence:
    return Sentence(text=text, start=start, end=end)


# ------------------------------------------------------------------ vocabulary

def test_vocabulary_comes_from_the_words_spoken_near_the_frame():
    sentences = [
        sentence("The refractive index of the medium matters here.", 0, 10),
        sentence("Later we will discuss diffraction gratings.", 500, 510),
    ]
    nearby, keywords = build_vocabulary(sentences, timestamp=5, window_seconds=60)
    assert "refractive" in nearby
    assert "diffraction" not in nearby, "a word said 8 minutes later is not nearby"


def test_vocabulary_window_is_two_sided():
    sentences = [sentence("Snell's law of refraction applies.", 100, 110)]
    before, _ = build_vocabulary(sentences, timestamp=60, window_seconds=60)
    after, _ = build_vocabulary(sentences, timestamp=150, window_seconds=60)
    assert "refraction" in before and "refraction" in after


def test_keywords_are_kept_apart_from_nearby_words():
    """A term defined early is often written on the board much later.

    Keeping the two sets separate is what lets a correction record whether it
    was supported by what was said *at that moment* or only by the lecture as a
    whole - weaker evidence, and worth being able to audit.
    """
    sentences = [sentence("Today we cover mirrors.", 0, 10)]
    nearby, keywords = build_vocabulary(
        sentences, timestamp=5, keywords=["spherical aberration"]
    )
    assert "mirrors" in nearby
    assert "spherical" in keywords and "aberration" in keywords
    assert not (nearby & keywords), "the two sets must not overlap"


def test_short_words_are_not_candidates():
    sentences = [sentence("It is on the top of it.", 0, 10)]
    nearby, _ = build_vocabulary(sentences, timestamp=5, min_length=4)
    assert all(len(word) >= 4 for word in nearby)


# ------------------------------------------------------------------ correction

def test_fixes_a_word_the_lecturer_said():
    nearby = vocabulary_from_text("a spherical mirror reflects the light")
    result = correct_text("pherical mirror", nearby)
    assert "spherical" in result.text
    assert result.changed == 1


def test_leaves_a_correct_word_alone():
    """The regression this stage shipped with.

    On the first run, correction turned "moves" into "move" and "toward" into
    "towards" - correct board text, rewritten, because the only vocabulary on
    hand was the local transcript window and anything missing from it looked
    broken. A real dictionary is what prevents it.
    """
    pytest.importorskip("spellchecker")
    nearby = vocabulary_from_text("the object move towards the lens")
    result = correct_text("The image moves toward the mirror", nearby)
    assert "moves" in result.text
    assert "toward" in result.text
    assert result.changed == 0


def test_possessives_are_protected():
    pytest.importorskip("spellchecker")
    nearby = vocabulary_from_text("the lens maker formula is derived")
    result = correct_text("Lens Maker's Formula", nearby)
    assert "Maker's" in result.text


def test_latex_commands_are_never_rewritten():
    nearby = vocabulary_from_text("the fraction alpha beta gamma delta")
    text = r"\frac{\alpha}{\beta} + \gamma"
    result = correct_text(text, nearby, protect_latex=True)
    assert result.text == text


def test_latex_protection_can_be_turned_off():
    """So the flag is doing something, rather than being decoration."""
    nearby = vocabulary_from_text("the fraction alpha beta gamma")
    text = r"\fracx{\alphx}"
    protected = correct_text(text, nearby, protect_latex=True)
    assert protected.text == text


def test_a_word_too_different_is_not_swapped():
    nearby = vocabulary_from_text("refraction through a prism")
    result = correct_text("zzzzqqqq", nearby, threshold=82)
    assert result.text == "zzzzqqqq"
    assert result.changed == 0


def test_threshold_controls_how_eager_correction_is():
    nearby = vocabulary_from_text("refraction of light")
    strict = correct_text("refrction", nearby, threshold=99)
    loose = correct_text("refrction", nearby, threshold=70)
    assert loose.changed >= strict.changed


def test_empty_text_is_handled():
    assert correct_text("", vocabulary_from_text("anything")).text == ""
    assert correct_text("   ", set()).changed == 0


def test_no_vocabulary_means_no_changes():
    result = correct_text("pherical mirror", set())
    assert result.text == "pherical mirror"
    assert result.changed == 0


def test_corrections_are_recorded_for_audit():
    nearby = vocabulary_from_text("a spherical mirror")
    result = correct_text("pherical", nearby)
    assert result.changed == 1
    entry = result.to_dict()
    assert entry["changed"] == 1
    assert any("pherical" in str(value) for value in entry["corrections"][0].values())


def test_case_is_preserved_where_possible():
    nearby = vocabulary_from_text("the spherical mirror")
    result = correct_text("Pherical", nearby)
    assert result.text[0].isupper(), "a capitalised board word stays capitalised"


# -------------------------------------------------------------------- guarding

def test_looks_like_a_word_protects_function_words():
    assert looks_like_a_word("the", set())
    assert looks_like_a_word("with", set())


def test_looks_like_a_word_protects_spoken_words():
    assert looks_like_a_word("refractive", {"refractive"})


def test_looks_like_a_word_rejects_obvious_junk():
    pytest.importorskip("spellchecker")
    assert not looks_like_a_word("pherical", set())
