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

    # Repetition collapse is pix2tex's characteristic failure, and without this
    # it scores *well*: a string like
    #     \varepsilon_{0}-\varepsilon_{0}-\varepsilon_{0}-...
    # has balanced braces, real LaTeX commands, a maths hint and an operator,
    # so every check above rewards it. Measured on the reference handwriting
    # lecture, every whole-board read came back in this shape. Penalising it
    # here is what stops a decoder loop being recorded as a confident formula.
    score -= 0.9 * repetition(text)

    return max(0.0, min(1.0, score))


def repetition(latex: str, min_unit: int = 3, max_unit: int = 40) -> float:
    """0..1 share of the string taken up by one *back-to-back* repeating unit.

    Consecutiveness is the whole point. A real formula reuses fragments - the
    lens maker's equation contains `\\frac{1}{` three times - so merely counting
    occurrences punishes correct LaTeX. A decoder stuck in a loop instead emits
    the same unit immediately after itself, over and over, which a genuine
    formula never does.
    """
    text = (latex or "").strip()
    if len(text) < 2 * min_unit:
        return 0.0

    best = 0
    limit = min(max_unit, len(text) // 2)
    for size in range(min_unit, limit + 1):
        for start in range(0, len(text) - 2 * size + 1):
            unit = text[start:start + size]
            run = 1
            while text[start + run * size:start + (run + 1) * size] == unit:
                run += 1
            if run >= 2:
                best = max(best, run * size)
    return round(min(1.0, best / len(text)), 4)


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
        from munch import Munch
        from pix2tex.cli import LatexOCR

        # pix2tex picks its own device, and its default says no GPU:
        #
        #     arguments = Munch({..., 'no_cuda': True, ...})
        #     self.args.device = ('cuda' if torch.cuda.is_available()
        #                         and not self.args.no_cuda else 'cpu')
        #
        # so `LatexOCR()` with no arguments runs on the CPU however much GPU
        # is sitting idle. This expert accepted a `device` and never passed it
        # on, which is how the first GPU run of the handwriting lecture came
        # out at 94 seconds a region with the card at 0% utilisation.
        #
        # The two paths below are pix2tex's own defaults and are relative on
        # purpose: LatexOCR resolves them inside its package directory through
        # its @in_model_path() decorator.
        arguments = Munch({
            "config": "settings/config.yaml",
            "checkpoint": "checkpoints/weights.pth",
            "no_cuda": self.device != "cuda",
            "no_resize": False,
        })
        log.info("loading pix2tex (asking for %s)", self.device)
        self._model = LatexOCR(arguments)

        # Say so if it landed somewhere else, rather than leaving a silent
        # CPU run to look like a slow GPU one.
        self.actual_device = getattr(self._model, "args", {}).get("device", "?")
        if self.actual_device != self.device:
            log.warning("pix2tex asked for %s but is running on %s",
                        self.device, self.actual_device)
        else:
            log.info("pix2tex running on %s", self.actual_device)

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
