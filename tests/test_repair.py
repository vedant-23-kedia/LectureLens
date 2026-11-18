"""Tests for the deterministic repairs.

The rule under test is the one that keeps this module honest: it repairs
towards the source and never towards a guess. Several tests below assert that
a repair does *not* happen, and those are the important ones - a module that
rewrites generated prose is far more dangerous when it is confident than when
it is cautious.
"""

from __future__ import annotations

from lecturelens.repair import restore_partial_dates


def test_the_real_error_is_repaired():
    """The animated history lecture. Hindi audio, translated, says "the late
    80s and 90s"; the notes said "the late 1980s and 1990s", next to
    Stanley's 1871 expedition and the fall of Spain - the scramble for
    Africa, so a century wrong."""
    source = ("In the late 80s and 90s, after taking control of Spain, the "
              "U.S. also included a colonial power. In 1871, Sir Henry "
              "Morton Stanley's journey was not innocent.")
    summary = ("In the late 1980s and 1990s, after the United States took "
               "control of Spain, it entered the colonial power structure. "
               "Earlier, in 1871, Stanley's expedition...")

    repaired, replaced = restore_partial_dates(summary, source)

    assert replaced == ["1980", "1990"]
    assert "the late 80s and 90s" in repaired
    assert "1980" not in repaired and "1990" not in repaired


def test_the_century_is_not_guessed():
    """The point of the module. The surrounding sentences make 1880s obvious
    to a reader, and supplying it would be this code inventing a century to
    replace the model's invented one - harder to catch, not easier."""
    source = "in the late 80s, after the 1871 expedition"
    repaired, _ = restore_partial_dates("in the late 1980s", source)

    assert "80s" in repaired
    assert "1880" not in repaired


def test_a_year_the_lecture_states_is_left_alone():
    assert restore_partial_dates("in 1871 he went", "In 1871, Stanley") == (
        "in 1871 he went", [])


def test_a_year_in_neither_form_is_left_alone():
    """It may be a fabrication and it may be a date OCR lost off a board.
    This cannot tell those apart, so it does nothing and lets the
    groundedness count report it to a person."""
    repaired, replaced = restore_partial_dates("in 1947 it ended",
                                               "nothing about that")
    assert (repaired, replaced) == ("in 1947 it ended", [])


def test_a_decade_the_lecture_spells_out_is_matched():
    repaired, replaced = restore_partial_dates("the 1980s saw growth",
                                               "the eighties saw growth")
    assert replaced == ["1980"]
    assert "80s" in repaired


def test_a_correctly_stated_decade_survives():
    """A lecture genuinely about the 1990s must come through untouched."""
    source = "the 1990s reforms began in earnest"
    assert restore_partial_dates("the 1990s reforms", source) == (
        "the 1990s reforms", [])


def test_an_apostrophe_form_is_recognised():
    repaired, replaced = restore_partial_dates("during the 1960s",
                                               "during the '60s")
    assert replaced == ["1960"]
    assert "60s" in repaired


def test_a_bare_year_becomes_the_decade_the_lecture_said():
    repaired, replaced = restore_partial_dates("by 1980 the shift was clear",
                                               "by the 80s the shift")
    assert replaced == ["1980"]
    assert "80s" in repaired


def test_a_year_followed_by_s_is_found_at_all():
    """`\\b1980\\b` does not match inside "1980s" - `s` is a word character -
    so the first version of this found no years in the very sentence it was
    written for."""
    _, replaced = restore_partial_dates("the 1980s", "the 80s")
    assert replaced == ["1980"]


def test_empty_input_is_safe():
    assert restore_partial_dates("", "") == ("", [])
    assert restore_partial_dates(None, None) == ("", [])


def test_a_summary_without_years_is_untouched():
    text = "A real image forms where the rays converge."
    assert restore_partial_dates(text, "rays converge") == (text, [])
