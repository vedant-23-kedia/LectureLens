"""Tests for making the mathematics render.

The fault these were written against: a physics PDF with 66 inline formulas,
every one of them printed as raw TeX because MathJax was configured for
`\\(...\\)` and the summariser writes `$...$`. The review called it "broken
math code", and it was - not broken mathematics, broken delimiters.

Several tests assert that something is *not* rewritten. Those matter most:
this module runs over every formula in the notes, and a tidy-up that quietly
changes what a formula says is far worse than one that leaves it ugly.
"""

from __future__ import annotations

from lecturelens.mathtext import (
    is_real_mathematics,
    protect_math,
    restore_math,
    tidy_formula,
    tidy_math,
    to_plain_text,
)


# --------------------------------------------------- what counts as maths

def test_a_fraction_is_mathematics():
    assert is_real_mathematics(r"\frac{1}{f}=\frac{1}{v}-\frac{1}{u}")


def test_a_greek_letter_is_mathematics():
    assert is_real_mathematics(r"\theta")


def test_a_subscripted_symbol_is_mathematics():
    assert is_real_mathematics("v_1 = u_2")


def test_a_bare_number_is_not_mathematics():
    """`$50$` and `$1887$` came from the model reaching for maths mode to set
    a number. Rendered they are an italic 50 in the middle of a sentence."""
    assert not is_real_mathematics("50")
    assert not is_real_mathematics("1887")


def test_a_percentage_is_not_mathematics():
    assert not is_real_mathematics(r"3\%")


def test_an_english_sentence_in_text_is_not_mathematics():
    assert not is_real_mathematics(r"\text{image size}= \text{object size}")


# ------------------------------------------------------- unwrapping to text

def test_a_number_loses_its_delimiters():
    out, counts = tidy_math("about $50$ ships")
    assert out == "about 50 ships"
    assert counts["unwrapped"] == 1


def test_a_percentage_becomes_a_percentage():
    assert tidy_math(r"grew $3\%$ a year")[0] == "grew 3% a year"


def test_words_in_text_become_words_with_their_spacing():
    """`\\text{a}= \\text{b}` has no space round the equals sign; maths mode
    supplied it and plain text does not."""
    assert to_plain_text(r"\,\text{image size}= \text{object size}\,") == (
        "image size = object size")


# ----------------------------------------------------- tidying real maths

def test_a_fraction_keeps_its_braces():
    """`\\frac{1}{f}` and `\\frac1f` render identically, which is exactly why
    rewriting one into the other is a trap for whoever reads the source next.
    An earlier version of this module did it by accident."""
    assert tidy_formula(r"\frac{1}{f}=\frac{1}{v}-\frac{1}{u}") == (
        r"\frac{1}{f}=\frac{1}{v}-\frac{1}{u}")


def test_a_bolded_digit_loses_its_bold():
    """pix2tex returned `{\\mathbf{1}}` for the digit 1 in the apparent-depth
    formula, which sets a bold 1 beside a roman one and reads as a different
    quantity."""
    assert tidy_formula(r"h\left({\mathbf{1}}-\frac{1}{\mu}\right)") == (
        r"h\left(1-\frac{1}{\mu}\right)")


def test_an_operator_name_keeps_its_roman_type():
    """`\\mathrm{shift}` is a named quantity, not decoration on a symbol."""
    assert r"\mathrm{shift}" in tidy_formula(
        r"{\mathrm{shift}}=h\left(1-\frac{1}{\mu}\right)")


def test_braces_wrapping_a_whole_fraction_are_dropped():
    assert tidy_formula(r"{\frac{1}{\mu}}") == r"\frac{1}{\mu}"


def test_a_bold_digit_inside_a_longer_group_leaves_it_balanced():
    """The optional outer braces are matched as a pair or not at all; taking
    one of them would leave the expression unbalanced, which is the failure
    the brace gate in latex_quality exists to catch."""
    out = tidy_formula(r"{\mathbf{1} + x}")
    assert out.count("{") == out.count("}")


def test_the_relation_itself_is_never_altered():
    """A sign error is a correctness fault for a person to catch. This module
    changes how a formula is set, never what it says."""
    for formula in (r"\frac{1}{f}=\frac{1}{v}-\frac{1}{u}",
                    r"\frac{1}{f}=\frac{1}{v}+\frac{1}{u}",
                    "f = R/2"):
        assert tidy_formula(formula).replace(" ", "") == formula.replace(" ", "")


# ------------------------------------------------------------- delimiters

def test_display_maths_is_put_on_its_own_lines():
    out, counts = tidy_math(r"Before $$x=y$$ after")
    assert "\n$$\nx=y\n$$\n" in out
    assert counts["display"] == 1


def test_bracket_display_delimiters_are_normalised():
    assert "$$" in tidy_math(r"\[\frac{1}{f}\]")[0]


def test_inline_maths_keeps_its_dollars():
    assert tidy_math(r"the angle $\theta$ here")[0] == r"the angle $\theta$ here"


def test_a_lone_dollar_in_prose_is_left_alone():
    """"a $5 tariff" must not be read as the start of a formula and swallow
    the rest of the paragraph."""
    text = "a $5 tariff on imports"
    assert tidy_math(text)[0] == text


# --------------------------------------------------------------- protection

def test_protected_maths_comes_back_byte_for_byte():
    text = r"See $v_1 = u_2$ and $$\frac{1}{f}=\frac{1}{v}$$ here."
    stripped, spans = protect_math(text)
    assert "$" not in stripped
    assert restore_math(stripped, spans) == text


def test_markdown_cannot_split_a_placeholder():
    """The placeholder is wrapped in NUL bytes because no Markdown construct
    can contain one. Underscores and stars inside a formula are what the
    converter used to eat."""
    text = r"$a_1 * b_2 _ c$"
    stripped, spans = protect_math(text)
    assert "_" not in stripped and "*" not in stripped
    assert restore_math(stripped, spans) == text


def test_restoring_without_spans_changes_nothing():
    assert restore_math("<p>plain</p>", []) == "<p>plain</p>"


def test_empty_input_is_safe():
    assert tidy_math("") == ("", {"unwrapped": 0, "tidied": 0, "display": 0})
    assert protect_math(None) == ("", [])
    assert restore_math(None, []) == ""


# ------------------------------------------------- comparing two formulas

def test_the_same_formula_set_two_ways_compares_equal():
    r"""The apparent-depth shift reached the prose as
    `h\left(1-\frac{1}{\mu}\right)` and the formula list as the same thing
    with different spacing and an extra pair of braces. Compared as strings
    it was printed twice on one page, which reads as two results."""
    from lecturelens.mathtext import formula_key
    a = r"{\mathrm{shift}}=h\left({1}-{\frac{1}{\mu}}\right)"
    b = r"\mathrm{shift} = h \left( 1 - \frac{1}{\mu} \right)"
    assert formula_key(a) == formula_key(b)


def test_two_different_formulas_do_not_compare_equal():
    """The sign is the whole difference between the lens and mirror
    formulas, and it must survive this."""
    from lecturelens.mathtext import formula_key
    assert formula_key(r"\frac{1}{f}=\frac{1}{v}-\frac{1}{u}") != formula_key(
        r"\frac{1}{f}=\frac{1}{v}+\frac{1}{u}")
