r"""Tests for the formula gate.

Every rejected string in here was taken from one physics lecture's real
output, and every accepted one is a formula that lecture actually taught. The
point of the gate is not that it is clever but that it is calibrated: it has
to reject what pix2tex returns from a smudge and keep what it returns from an
equation, and those two sets came from the same model on the same video.
"""

from __future__ import annotations

import pytest

from lecturelens.latex_quality import (
    braces_balanced,
    canonical_relation,
    garbled_words,
    has_mathematical_content,
    is_readable_formula,
    readable_formulas,
    salvage_formula,
    unattested_relations,
    unknown_commands,
)

# Real pix2tex output from OgbBtDCNELA, each of which was published as
# display mathematics in the notes and rendered as a LaTeX error in the PDF.
NOISE = [
    r"1{\cfrac{\cfrac{1}{-}}1.{\cfrac{1}{1}}",
    r"\int{\mathbf\Phi}\ {\stackrel{\longrightarrow}{v}}{\mathit{v}}\qquad u",
    r"\begin{array}{l}{{\mathrm{~[QCD]fiflCQtior]\cdot~}\ m\not=\frac{u}{u}}\end",
    r"\frac{\mathrm{^14ircor\,for\roulos}}{\mathrm{^1}}",
    r"{\scriptstyle\mathrm{infecer\,Meqrlicetior}}={\frac{I}{D}}",
    r"{\mathcal A}_{\L}=0_{\L}",
    r"{\mathcal{A}}{\mathcal{I}}",
    r"\frac{\beta}{\beta}_{\mathrm{i}}",
]

# Formulas from the same lecture, written the way the notes should carry them.
REAL = [
    r"\frac{1}{f}=\frac{1}{v}-\frac{1}{u}",
    r"\frac{1}{f}=\frac{1}{v}+\frac{1}{u}",
    r"f=\frac{R}{2}",
    r"m=-\frac{v}{u}",
    r"\frac{\sin i}{\sin r}=\mu_{12}",
    r"P=\frac{1}{f}",
    r"{\mathrm{shift}}=h\left(1-\frac{1}{\mu}\right)",
    r"\frac{1}{f}=(\mu-1)\left(\frac{1}{R_{1}}-\frac{1}{R_{2}}\right)",
]


@pytest.mark.parametrize("latex", NOISE)
def test_real_recogniser_noise_is_rejected(latex):
    assert not is_readable_formula(latex)


@pytest.mark.parametrize("latex", REAL)
def test_real_formulas_are_kept(latex):
    assert is_readable_formula(latex)


# ------------------------------------------------------------ the pieces

def test_unbalanced_braces_are_caught():
    assert not braces_balanced(r"\frac{1}{f")
    assert not braces_balanced(r"\frac{1}{f}}")
    assert braces_balanced(r"\frac{1}{f}")


def test_begin_without_end_is_unbalanced():
    assert not braces_balanced(r"\begin{array}{l}{x}")
    assert braces_balanced(r"\begin{array}{l}{x}\end{array}")


def test_a_subscripted_label_is_not_a_formula():
    """`F_{1}` and `R_{2}` label a ray diagram. Admitting `_` as an operator
    let every axis label through, which is how `(a)` and `F1}` became
    captions and display equations."""
    assert not is_readable_formula(r"F_{1}")
    assert not is_readable_formula(r"R_{2}")
    assert not has_mathematical_content(r"F_{1}")


def test_a_figure_letter_is_not_a_formula():
    assert not is_readable_formula("(a)")
    assert not is_readable_formula(">")


def test_an_invented_command_is_caught():
    assert unknown_commands(r"\frac{\roulos}{2}") == ["roulos"]
    assert unknown_commands(r"\frac{\mu}{2}") == []


def test_a_quantity_name_in_mathrm_is_allowed():
    """The first version of this gate rejected any word inside `\\mathrm`,
    and so threw away the apparent-shift formula - correct, and one of the
    few the recogniser got right on that lecture."""
    assert garbled_words(r"{\mathrm{shift}}=h") == []
    assert is_readable_formula(r"{\mathrm{shift}}=h\left(1-\frac{1}{\mu}\right)")


def test_a_misread_word_in_mathrm_is_caught():
    assert garbled_words(r"\mathrm{Meqrlicetior}") == ["Meqrlicetior"]


def test_a_nested_command_is_not_reported_as_a_garbled_word():
    """`\\cdot` inside `\\mathrm{...}` is a command, not a misreading, and
    reporting it as one would make the message useless."""
    assert "cdot" not in garbled_words(r"\mathrm{shift \cdot app}")


def test_a_symbol_over_itself_is_noise():
    """Not a formula anyone writes - what the recogniser returns when it sees
    the same shape twice."""
    assert not is_readable_formula(r"\frac{u}{u}=2")
    assert not is_readable_formula(r"\frac{\beta}{\beta}=1")


# ------------------------------------------------------------- salvaging

def test_a_formula_padded_with_noise_is_trimmed():
    """pix2tex is handed a crop, not a formula, so an equation with a sketch
    beside it comes back as the equation followed by whatever the sketch
    became. The equation is still worth having."""
    padded = (r"{\mathrm{shift}}=h\left(1-\frac{1}{\mu}\right)"
              r"\qquad\sim\gamma\Biggl{\overset{\longleftrightarrow}{\iiint}}")
    assert not is_readable_formula(padded)
    assert salvage_formula(padded) == r"{\mathrm{shift}}=h\left(1-\frac{1}{\mu}\right)"


def test_nothing_salvageable_returns_empty():
    assert salvage_formula(r"1{\cfrac{\cfrac{1}{-}}1.{\cfrac{1}{1}}") == ""


def test_a_clean_formula_is_returned_unchanged():
    assert salvage_formula(r"f=\frac{R}{2}") == r"f=\frac{R}{2}"


def test_salvaging_records_what_was_there_before():
    """The cache has to keep the recogniser's real output, or the next person
    to measure OCR quality measures this gate instead."""
    padded = (r"{\mathrm{shift}}=h\left(1-\frac{1}{\mu}\right)"
              r"\qquad\sim\gamma\Biggl{\overset{\longleftrightarrow}{\iiint}}")
    kept = readable_formulas([{"content": padded}])
    assert len(kept) == 1
    assert kept[0]["salvaged"] is True
    assert kept[0]["content_raw"] == padded
    assert kept[0]["content"] != padded


def test_readable_formulas_drops_the_rest():
    items = [{"content": latex} for latex in NOISE]
    assert readable_formulas(items) == []


def test_readable_formulas_leaves_a_clean_item_alone():
    item = {"content": r"f=\frac{R}{2}", "confidence": 0.9}
    kept = readable_formulas([item])
    assert kept == [item]
    assert "salvaged" not in kept[0]


# --------------------------------------------------------- groundedness

def test_the_same_relation_written_two_ways_compares_equal():
    assert (canonical_relation(r"\frac{1}{f}=\frac{1}{v}-\frac{1}{u}")
            == canonical_relation(r"\displaystyle\frac{1}{f} = \frac{1}{v} - \frac{1}{u}"))


def test_a_sign_survives_canonicalisation():
    """The whole point. The lens and mirror formulas differ by one
    character, and they are not interchangeable."""
    assert (canonical_relation(r"\frac{1}{f}=\frac{1}{v}-\frac{1}{u}")
            != canonical_relation(r"\frac{1}{f}=\frac{1}{v}+\frac{1}{u}"))


def test_the_real_hallucination_is_caught():
    """Section 9 of the physics lecture. The board said "Lens Formula &
    Magnification" and every formula under it was noise, so the summariser
    supplied the mirror formula for a lens - while the lecturer, in the
    section's own transcript, had stated the lens-maker formula instead.
    """
    spoken = ("Now, the focal length is given by the lens maker formula, "
              "which is nothing but 1 by f is equal to mu minus 1 into 1 by "
              "r1 minus 1 by r2.")
    summary = (r"The lens formula and magnification are "
               r"\[\frac{1}{f}= \frac{1}{v}+ \frac{1}{u}\]")
    assert unattested_relations(summary, spoken) == ["1/f=1/v+1/u"]


def test_a_formula_the_lecturer_said_aloud_is_attested():
    """Section 10 of the same lecture, where the model got it right. A check
    that flagged this too would be a check nobody reads."""
    spoken = "the lens formula, which is 1 by f is equal to 1 by v minus 1 by u"
    summary = r"through \[\frac{1}{f}= \frac{1}{v}-\frac{1}{u}\]"
    assert unattested_relations(summary, spoken) == []


def test_a_formula_written_on_the_board_is_attested():
    """Speech is one source and the board is the other; a formula only
    written down is still grounded."""
    board = r"f=\frac{R}{2}"
    summary = r"and so $f = \frac{R}{2}$ for a spherical mirror"
    assert unattested_relations(summary, board) == []


def test_prose_without_mathematics_flags_nothing():
    assert unattested_relations("A real image forms where the rays meet.",
                                "rays converge") == []


def test_inline_and_display_mathematics_are_both_checked():
    inline = r"we have $a=b+c$ here"
    display = r"we have \[a=b+c\] here"
    assert unattested_relations(inline, "") == unattested_relations(display, "")
    assert unattested_relations(inline, "") != []


def test_standard_commands_a_writer_uses_are_known():
    r"""The list was assembled from what pix2tex emits. A model writing
    prose reaches wider: `\perp` and `\parallel`, in the transverse and
    lateral magnification formulas, were reported as commands that do not
    exist - in formulas that render perfectly."""
    from lecturelens.latex_quality import unknown_commands
    assert unknown_commands(r"m_{\perp}= \frac{h_i}{h_o}= \frac{v}{u}") == []
    assert unknown_commands(r"m_{\parallel}= \frac{v^{2}}{u^{2}}") == []


def test_an_invented_command_is_still_unknown():
    from lecturelens.latex_quality import unknown_commands
    assert unknown_commands(r"\roulos{x}") == ["roulos"]
