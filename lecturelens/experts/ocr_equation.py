"""Equation expert: pix2tex, image of a formula -> LaTeX.

An equation read as plain text loses its structure: "1/f = (mu-1)(1/R1 - 1/R2)"
flattened into a line of characters is nearly useless in notes, and useless for
generating a quiz question about it. pix2tex outputs LaTeX, so the fraction,
the subscripts and the grouping survive into the notes and the PDF.

pix2tex has no confidence output, so one is derived from the structure of what
it returned - see `latex_plausibility`. The fusion layer needs *some* number to
weigh board content against the transcript, and a silently fabricated 1.0 would
be worse than a rough estimate.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

from lecturelens.experts.base import Expert, ExpertOutput
from lecturelens.experts.ocr_printed import _unpack

log = logging.getLogger(__name__)

# Balanced delimiters and a LaTeX command vocabulary are the cheap structural
# checks that separate a plausible formula from a mangled one.
_COMMAND = re.compile(r"\\[a-zA-Z]+")
_MATH_HINT = re.compile(
    r"\\(frac|sqrt|sum|int|alpha|beta|mu|theta|lambda|pi|cdot|times|partial|infty)"
)


def latex_plausibility(latex: str) -> float:
    """A 0..1 guess at whether this LaTeX is a real formula.

    Not a probability from the model - pix2tex gives none - but a structural
    score: balanced braces, presence of LaTeX commands or mathematical symbols,
    and a sane length. Recorded in meta so it is never mistaken for a true
    model confidence.
    """
    text = (latex or "").strip()
    if not text:
        return 0.0

    score = 0.35   # it returned something at all

    opens, closes = text.count("{"), text.count("}")
    if opens == closes:
        score += 0.2
    elif abs(opens - closes) > 2:
        score -= 0.15

    if _COMMAND.search(text):
        score += 0.15
    if _MATH_HINT.search(text):
        score += 0.15
    if any(symbol in text for symbol in "=+-<>"):
        score += 0.1
    if len(text) < 3 or len(text) > 400:
        score -= 0.2

    return max(0.0, min(1.0, score))


class EquationExpert(Expert):
    """Converts an image of an equation into LaTeX with pix2tex."""

    name = "equation"
    modality = "equation"

    def __init__(self, device: str = "cpu", min_confidence: float = 0.4):
        self.device = device
        self.min_confidence = min_confidence
        self._model = None

    def _load(self) -> None:
        if self._model is not None:
            return
        from pix2tex.cli import LatexOCR

        log.info("loading pix2tex")
        self._model = LatexOCR()

    def process(self, item) -> ExpertOutput:
        from PIL import Image

        path, start, end, meta_in = _unpack(item)
        latex = ""
        error = None
        try:
            self._load()
            latex = self._model(Image.open(path).convert("RGB")) or ""
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            log.warning("pix2tex failed on %s: %s", path, error)

        confidence = latex_plausibility(latex)
        return ExpertOutput(
            modality="equation",
            content=latex.strip(),
            confidence=confidence,
            start=start,
            end=end,
            meta={
                **meta_in,
                "engine": "pix2tex",
                "confidence_is_structural": True,
                "error": error,
                "image": str(path),
            },
        )
