"""Making the mathematics in the notes actually render.

Three faults were found in the exported PDFs, and all three produce the same
symptom - a reader sees TeX source where an equation should be:

1. **The delimiter nobody configured.** MathJax was set up for ``\\(...\\)``
   only, and the summariser writes ``$...$`` - 66 of them in one physics
   lecture. Every one printed as literal `$\\theta$` on the page. This is the
   whole of what the review meant by "broken math code": the gated display
   equations were fine, and the prose around them was raw source.

2. **Markdown reaching the TeX first.** The pipeline is Markdown -> HTML ->
   MathJax, so python-markdown sees the mathematics before MathJax does. With
   `nl2br` switched on it inserts ``<br />`` *inside* a ``$$`` block, and
   emphasis rules can eat an underscore or a star in a subscript. The fix is
   to take the mathematics out of the text before the converter runs and put
   it back afterwards, which is what `protect_math` and `restore_math` do.

3. **Mathematics that is not mathematics.** ``$50$``, ``$1887$``, ``$3\\%$``
   and ``$\\text{image size} = \\text{object size}$`` are the model reaching
   for maths mode to typeset a number or an English sentence. Rendered they
   are merely ugly - a serif 50 in the middle of a line - and unrendered they
   are noise. `tidy_math` unwraps them into ordinary text.

What is deliberately not here: rewriting the mathematics itself. If the
recogniser or the model produced a wrong formula, that is a correctness fault
for `lecturelens.latex_quality` to gate and for a human to catch. This module
only changes how a formula is delimited and presented, never what it says -
with the single exception of stripping presentation commands (`\\mathbf`,
`\\scriptstyle`) that OCR attached to a digit.
"""

from __future__ import annotations

import logging
import re

log = logging.getLogger(__name__)

#: Every way mathematics is delimited in these notes, longest first so that
#: `$$` is never mistaken for two empty `$` spans. Group 1 of each is the
#: content; the surrounding delimiters are kept out of it.
_SPANS = (
    ("display", re.compile(r"\$\$(.+?)\$\$", re.S)),
    ("display", re.compile(r"\\\[(.+?)\\\]", re.S)),
    ("inline", re.compile(r"\\\((.+?)\\\)", re.S)),
    # A single `$` pair on one line. Kept to one line on purpose: an unpaired
    # `$` in prose ("a $5 tariff") would otherwise swallow a paragraph.
    ("inline", re.compile(r"(?<![\$\\])\$([^\$\n]+?)\$(?!\$)")),
)

#: Presentation commands OCR wraps around perfectly ordinary symbols. pix2tex
#: emitted `{\mathbf{1}}` for the digit 1 in the apparent-depth formula, which
#: renders as a bold 1 beside a roman one and reads as a different quantity.
#:
#: The optional outer braces are part of the pattern on purpose. Stripping
#: them with a general "braces around a single token do nothing" rule looked
#: equivalent and was not: it also fired on `\frac{1}{f}`, rewriting it to
#: `\frac1f`. That renders the same and is a trap for the next reader, so the
#: braces are only removed where this match put them in reach.
_PRESENTATION_CMD = (r"\\(?:mathbf|mathrm|textbf|textit|boldsymbol"
                     r"|scriptstyle|textstyle|displaystyle)")
_PRESENTATION = re.compile(
    # `{\mathbf{1}}` - both braces matched together, never one of them, so a
    # longer expression like `{\mathbf{1} + x}` cannot be left unbalanced.
    rf"\{{\s*{_PRESENTATION_CMD}\s*\{{\s*([0-9]+|[a-zA-Z])\s*\}}\s*\}}"
    rf"|{_PRESENTATION_CMD}\s*\{{\s*([0-9]+|[a-zA-Z])\s*\}}")


def _drop_presentation(text: str) -> str:
    """Remove `\\mathbf` and friends from around a lone digit or letter."""
    return _PRESENTATION.sub(lambda m: m.group(1) or m.group(2), text)

#: A `\text{...}` holding plain words, which should be plain words.
_TEXT_WORDS = re.compile(r"\\(?:text|mathrm|mbox)\s*\{\s*([A-Za-z][A-Za-z \-]*?)\s*\}")

#: Thin-space padding the model likes to put at the edges of an inline span.
_EDGE_SPACE = re.compile(r"^(?:\\[,;:!> ]|\s)+|(?:\\[,;:!> ]|\s)+$")

#: What makes a span genuinely mathematical. Without one of these the span is
#: a number or an English phrase that happens to be in maths mode.
_IS_MATHS = re.compile(
    r"\\frac|\\dfrac|\\cfrac|\\sqrt|\\sum|\\int|\\prod|\\lim|\\partial"
    r"|\\theta|\\mu|\\alpha|\\beta|\\lambda|\\pi|\\phi|\\omega|\\Delta|\\delta"
    r"|\\times|\\div|\\pm|\\circ|\\infty|\\approx|\\neq|\\leq|\\geq|\\cdot"
    r"|\\left|\\right|\\begin|\\hat|\\vec|\\bar|\\overline"
    r"|[\^_]\s*[\{0-9A-Za-z]"      # a subscript or superscript
    r"|[A-Za-z]\s*[=+\-/<>]\s*[\\A-Za-z0-9]"   # a relation between symbols
)

#: Entities a bare percentage or currency needs when it comes out of maths
#: mode and into HTML-bound Markdown.
_UNESCAPE = ((r"\%", "%"), (r"\$", "$"), (r"\&", "&amp;"),
             (r"\_", "_"), (r"\#", "#"))


def is_real_mathematics(latex: str) -> bool:
    """Does this span need a maths renderer, or is it a number in disguise?

    `$50$` and `$3\\%$` do not: they are a number and a percentage, and maths
    mode only makes them italic and badly spaced. `$\\frac{1}{f}$` does.
    """
    text = (latex or "").strip()
    if not text:
        return False
    return bool(_IS_MATHS.search(text))


def to_plain_text(latex: str) -> str:
    """A maths span rendered as the ordinary text it actually was.

    Used only on spans `is_real_mathematics` has rejected, so there is no
    structure here to lose - at most a `\\text{}` wrapper, an escaped percent
    sign and some padding.
    """
    text = _EDGE_SPACE.sub("", latex or "")
    text = _TEXT_WORDS.sub(r"\1", text)
    text = _drop_presentation(text)
    for escaped, plain in _UNESCAPE:
        text = text.replace(escaped, plain)
    # `{...}` round a whole word is grouping, not content. Safe here and only
    # here: this span has already been judged not to be mathematics, so there
    # is no `\frac` whose arguments these braces could be.
    text = re.sub(r"\{\s*([^{}]*?)\s*\}", r"\1", text)
    text = re.sub(r"\\[,;:!]", " ", text)
    # "image size= object size" - the model's spacing, which maths mode used
    # to hide and plain text does not.
    text = re.sub(r"\s*([=<>])\s*", r" \1 ", text)
    return re.sub(r"\s+", " ", text).strip()


def tidy_formula(latex: str) -> str:
    """Clean a span that *is* mathematics, without changing what it says."""
    text = _EDGE_SPACE.sub("", latex or "")
    text = _drop_presentation(text)
    # `{\frac{a}{b}}` - the outer braces group a single command and do nothing.
    text = re.sub(r"\{\s*(\\(?:d|c)?frac\{[^{}]*\}\{[^{}]*\})\s*\}", r"\1", text)
    return re.sub(r"[ \t]+", " ", text).strip()


def tidy_math(text: str) -> tuple[str, dict]:
    """Rewrite every maths span in a document so it renders as it should.

    -> (the rewritten text, counts of what was done)

    Real mathematics keeps its delimiters and is tidied. Spans that are not
    mathematics lose their delimiters and become text. Display spans are
    normalised onto their own lines, because a `$$` with prose on the same
    line is a Markdown paragraph with TeX in it.
    """
    counts = {"unwrapped": 0, "tidied": 0, "display": 0}

    def rewrite(kind: str):
        def apply(match: re.Match) -> str:
            body = match.group(1)
            if not is_real_mathematics(body):
                counts["unwrapped"] += 1
                return to_plain_text(body)
            cleaned = tidy_formula(body)
            if cleaned != body.strip():
                counts["tidied"] += 1
            if kind == "display":
                counts["display"] += 1
                return f"\n\n$$\n{cleaned}\n$$\n\n"
            return f"${cleaned}$"
        return apply

    out = text or ""
    for kind, pattern in _SPANS:
        out = pattern.sub(rewrite(kind), out)
    # The display rewrite above can leave runs of blank lines behind.
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out, counts


#: Spacing and grouping that change how a formula is set but not what it
#: says. Stripped before two formulas are compared.
_COSMETIC = re.compile(
    r"\\(?:left|right|displaystyle|textstyle|scriptstyle|,|;|:|!|\s)|[\s{}]")


def formula_key(latex: str) -> str:
    """A formula reduced to what it asserts, for comparing two of them.

    The study document prints a topic's formulas under a heading only when
    the prose did not already set them out. Comparing the two as strings
    failed the first time it mattered: the apparent-depth shift appeared in
    the prose as `h\\left(1-\\frac{1}{\\mu}\\right)` and in the formula list
    as the same thing with different spacing and an extra pair of braces, so
    it was printed twice on one page - which reads as two different results.
    """
    return _COSMETIC.sub("", latex or "")


_PLACEHOLDER = "\x00MATH{}\x00"
_PLACEHOLDER_RE = re.compile(r"\x00MATH(\d+)\x00")


def protect_math(text: str) -> tuple[str, list[str]]:
    """Lift every maths span out of the text, leaving placeholders behind.

    python-markdown must not see TeX. With `nl2br` enabled it puts a ``<br />``
    between the ``$$`` and the formula, and its emphasis rules treat a pair of
    underscores in subscripts as italics. Both corrupt the source MathJax then
    has to parse, and MathJax fails quietly - it leaves the raw text on the
    page, which is exactly the fault being fixed.

    The placeholder is wrapped in NUL bytes because no Markdown construct can
    contain one, so nothing the converter does can split it.
    """
    spans: list[str] = []

    def take(match: re.Match) -> str:
        spans.append(match.group(0))
        return _PLACEHOLDER.format(len(spans) - 1)

    out = text or ""
    for _, pattern in _SPANS:
        out = pattern.sub(take, out)
    return out, spans


def restore_math(html: str, spans: list[str]) -> str:
    """Put the maths back into converted HTML, exactly as it was taken out."""
    def give(match: re.Match) -> str:
        index = int(match.group(1))
        return spans[index] if index < len(spans) else match.group(0)

    return _PLACEHOLDER_RE.sub(give, html or "")
