"""Tests for choosing the right recogniser per board region.

Indian lecture decks mix English and Hindi on one slide often enough that the
right unit is the region rather than the lecture. The choice cannot be made on
PaddleOCR's confidence: on a deck of English slides it reported 1.00 for "Is
globalisation just a recenteconomic Spice Route Reppes system?" and 0.91 for a
line of hallucinated CJK glyphs. Script presence is the signal instead, and it
is unambiguous - an English recogniser has no Devanagari in its character set,
so it cannot produce any.
"""

from __future__ import annotations

import pytest

from lecturelens.experts.ocr_printed import PrintedTextExpert, devanagari_share


# ------------------------------------------------------- the script measure

def test_english_has_no_devanagari():
    assert devanagari_share("Silk Routes link the world") == 0.0


def test_hindi_is_all_devanagari():
    assert devanagari_share("रेशम मार्ग") == 1.0


def test_a_mixed_line_is_in_between():
    share = devanagari_share("रेशम मार्ग / Silk Routes")
    assert 0.0 < share < 1.0


def test_digits_and_punctuation_do_not_count():
    """Only letters carry script; "3000 BCE -" would otherwise read as
    English and drag a Hindi region's share down."""
    assert devanagari_share("123 -- !!") == 0.0
    assert devanagari_share("रेशम 123") == 1.0


def test_empty_text_is_not_devanagari():
    assert devanagari_share("") == 0.0
    assert devanagari_share(None) == 0.0


# ------------------------------------------------------------ the selection

class FakeExpert(PrintedTextExpert):
    """Returns scripted readings per language, so selection can be tested
    without loading PaddleOCR."""

    def __init__(self, readings, **kwargs):
        super().__init__(**kwargs)
        self.readings = readings
        self.asked = []

    def read(self, path, lang=None):
        lang = lang or self.lang
        self.asked.append(lang)
        return [{"text": t, "confidence": 0.9, "box": None}
                for t in self.readings.get(lang, [])]


def test_a_devanagari_reading_wins_over_an_english_one():
    """The Hindi-board case: English returns noise, Hindi returns words."""
    expert = FakeExpert({"en": ["R QUIUR 3R HROA"], "hi": ["रेशम मार्ग"]},
                        lang="en", also_try=("hi",))
    lines, script = expert.read_best("x.png")
    assert script == "hi"
    assert lines[0]["text"] == "रेशम मार्ग"


def test_an_english_board_is_left_to_the_english_model():
    """Most boards are English, and the alternative must not disturb them."""
    expert = FakeExpert({"en": ["Silk Routes"], "hi": ["सिल्क"]},
                        lang="en", also_try=("hi",))
    _lines, script = expert.read_best("x.png")
    assert script == "en"


def test_a_mixed_board_keeps_the_reading_with_both_scripts():
    expert = FakeExpert(
        {"en": ["/ Silk Routes"], "hi": ["रेशम मार्ग / Silk Routes"]},
        lang="en", also_try=("hi",))
    lines, script = expert.read_best("x.png")
    assert script == "hi"
    assert "Silk Routes" in lines[0]["text"]


def test_two_latin_readings_keep_the_configured_recogniser():
    """This test first asserted the opposite - that a longer reading wins
    regardless of script - and the code was right to disagree. `also_try`
    exists to catch another script, not to second-guess the English model on
    English text, where it is the specialist and a longer reading may simply
    be hallucinated extra lines."""
    expert = FakeExpert({"en": ["Silk"], "hi": ["Silk Routes link the world"]},
                        lang="en", also_try=("hi",))
    lines, script = expert.read_best("x.png")
    assert script == "en"
    assert lines[0]["text"] == "Silk"


def test_a_devanagari_reading_that_lost_most_of_the_text_is_rejected():
    """A few Devanagari characters where English read a full line is a
    misread, not another script - taking it would throw the region away."""
    expert = FakeExpert(
        {"en": ["Silk Routes link Asia with Europe and northern Africa"],
         "hi": ["रेशम"]},
        lang="en", also_try=("hi",))
    _lines, script = expert.read_best("x.png")
    assert script == "en"


def test_without_alternates_only_the_configured_script_is_tried():
    """Each extra script costs a second pass and a second model in memory."""
    expert = FakeExpert({"en": ["Silk Routes"]}, lang="en")
    _lines, script = expert.read_best("x.png")
    assert script == "en"
    assert expert.asked == ["en"]


def test_the_configured_language_is_not_tried_twice():
    expert = FakeExpert({"en": ["Silk"]}, lang="en", also_try=("en", "hi"))
    expert.read_best("x.png")
    assert expert.asked.count("en") == 1


def test_an_empty_reading_loses_to_any_reading():
    expert = FakeExpert({"en": [], "hi": ["रेशम"]}, lang="en", also_try=("hi",))
    _lines, script = expert.read_best("x.png")
    assert script == "hi"
