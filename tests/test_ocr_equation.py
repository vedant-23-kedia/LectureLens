"""Tests for the equation expert's confidence proxy.

pix2tex returns no confidence, so one is derived from the structure of the
LaTeX it produced. The fusion layer weighs board content against the transcript
using that number, so a confident-looking score on a mangled formula would
quietly push nonsense into the notes.

pix2tex itself is not run here - the model is 97MB and slow on CPU. What is
tested is the scoring, against both real formulas and the exact degenerate
strings observed on the reference handwriting lecture.
"""

from __future__ import annotations

import pytest

from lecturelens.experts.ocr_equation import latex_plausibility, repetition


REAL = {
    "lens maker": r"\frac{1}{f} = (\mu - 1)\left(\frac{1}{R_1} - \frac{1}{R_2}\right)",
    "quadratic": r"x = \frac{-b \pm \sqrt{b^2-4ac}}{2a}",
    "sum": r"\sum_{i=1}^{n} i = \frac{n(n+1)}{2}",
    "mirror": r"\frac{1}{v} + \frac{1}{u} = \frac{2}{R}",
}

# Exactly what pix2tex returned when handed a whole whiteboard.
COLLAPSED = {
    "epsilon run": r"\varepsilon_{0}-\varepsilon_{0}-\varepsilon_{0}-\varepsilon_{0}-\varepsilon_{0}",
    "gamma array": r"\begin{array}{l}{{\frac{\Gamma_{n}-\epsilon_{n}-\epsilon_{n}-\epsilon_{n}-\epsilon_{n}-\epsilon_{n}-\epsilon_{n}}}}",
    "digits": "0 0000000000000000000000000000000000050005000",
}


# ------------------------------------------------------------------ the proxy

def test_empty_latex_scores_zero():
    assert latex_plausibility("") == 0.0
    assert latex_plausibility("   ") == 0.0


@pytest.mark.parametrize("name", sorted(REAL))
def test_real_formulas_score_well(name):
    assert latex_plausibility(REAL[name]) >= 0.6, name


@pytest.mark.parametrize("name", sorted(COLLAPSED))
def test_degenerate_output_is_not_confident(name):
    """A decoder loop must not be recorded as a confident formula.

    Every check in the proxy - balanced braces, LaTeX commands, maths hints, an
    operator - *rewards* these strings, because they are made of real LaTeX
    fragments. Without the repetition penalty they outscored some genuine
    formulas.
    """
    assert latex_plausibility(COLLAPSED[name]) < 0.4, name


def test_real_formulas_beat_collapsed_ones():
    worst_real = min(latex_plausibility(t) for t in REAL.values())
    best_collapsed = max(latex_plausibility(t) for t in COLLAPSED.values())
    assert worst_real > best_collapsed


def test_unbalanced_braces_lower_the_score():
    balanced = latex_plausibility(r"\frac{a}{b} = c")
    unbalanced = latex_plausibility(r"\frac{a}{b = c{{{")
    assert unbalanced < balanced


def test_score_stays_in_range():
    for text in list(REAL.values()) + list(COLLAPSED.values()) + ["", "x", "?" * 500]:
        assert 0.0 <= latex_plausibility(text) <= 1.0


# -------------------------------------------------------------- repetition

def test_repetition_ignores_legitimate_reuse():
    """The lens maker's formula contains `\\frac{1}{` three times.

    Counting occurrences rather than consecutive runs punished it as if it were
    a decoder loop, which is why repetition measures back-to-back repeats only.
    """
    assert repetition(REAL["lens maker"]) == 0.0


@pytest.mark.parametrize("name", sorted(COLLAPSED))
def test_repetition_catches_a_decoder_loop(name):
    assert repetition(COLLAPSED[name]) > 0.5, name


def test_repetition_of_short_text_is_zero():
    assert repetition("") == 0.0
    assert repetition("ab") == 0.0


def test_repetition_is_a_fraction():
    for text in list(REAL.values()) + list(COLLAPSED.values()):
        assert 0.0 <= repetition(text) <= 1.0


def test_a_fully_repeated_string_scores_near_one():
    assert repetition("abcd" * 12) > 0.9
