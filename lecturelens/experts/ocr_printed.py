"""Printed-text expert: PaddleOCR over slides and typed board content.

PaddleOCR does detection and recognition together, returning a box, a string
and a confidence per text line. That per-line confidence is what the fusion
layer later uses to decide whether to trust the board or the transcript, so it
is kept rather than averaged away.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from lecturelens.experts.base import Expert, ExpertOutput

log = logging.getLogger(__name__)

_ENGINE = None


class PrintedTextExpert(Expert):
    """Reads printed text with PaddleOCR."""

    name = "printed"
    modality = "printed"

    def __init__(
        self,
        lang: str = "en",
        use_angle_cls: bool = True,
        min_confidence: float = 0.5,
        device: str = "cpu",
        enable_mkldnn: bool = False,
    ):
        self.lang = lang
        self.use_angle_cls = use_angle_cls
        self.min_confidence = min_confidence
        self.device = device
        self.enable_mkldnn = enable_mkldnn

    @property
    def engine(self):
        """One shared PaddleOCR instance - it is expensive to construct."""
        global _ENGINE
        if _ENGINE is None:
            from paddleocr import PaddleOCR

            log.info("loading PaddleOCR (lang=%s)", self.lang)
            # oneDNN must be off. With it enabled, paddlepaddle's new PIR
            # executor raises "ConvertPirAttribute2RuntimeAttribute not support
            # pir::ArrayAttribute<pir::DoubleAttribute>" on CPU and every
            # recognition returns nothing - which looks exactly like a board
            # with no text on it rather than like a crash.
            base = {"lang": self.lang, "enable_mkldnn": self.enable_mkldnn}
            # PaddleOCR's constructor keywords have shifted across versions;
            # try the modern spelling and fall back to the older one.
            try:
                _ENGINE = PaddleOCR(
                    **base, use_textline_orientation=self.use_angle_cls
                )
            except (TypeError, ValueError):
                _ENGINE = PaddleOCR(**base, use_angle_cls=self.use_angle_cls)
        return _ENGINE

    def process(self, item) -> ExpertOutput:
        """`item` is a board dict (path + timestamp) or an image path."""
        path, start, end, meta_in = _unpack(item)
        lines = self.read(path)

        kept = [line for line in lines if line["confidence"] >= self.min_confidence]
        text = "\n".join(line["text"] for line in kept)
        confidence = (
            float(np.mean([line["confidence"] for line in kept])) if kept else 0.0
        )

        return ExpertOutput(
            modality="printed",
            content=text,
            confidence=confidence,
            start=start,
            end=end,
            meta={
                **meta_in,
                "engine": "paddleocr",
                "lines": kept,
                "lines_total": len(lines),
                "lines_dropped": len(lines) - len(kept),
                "image": str(path),
            },
        )

    def read(self, path: str | Path) -> list[dict]:
        """-> [{text, confidence, box}] for every detected line."""
        try:
            result = self.engine.predict(str(path))
        except AttributeError:
            result = self.engine.ocr(str(path))
        except Exception as exc:
            # Loud, because a silent failure here is indistinguishable from a
            # blank board and cost us a whole run once already.
            log.error("PaddleOCR failed on %s: %s: %s", path, type(exc).__name__, exc)
            return []
        return _normalise_paddle_result(result)


def _normalise_paddle_result(result) -> list[dict]:
    """Flatten PaddleOCR output, whose shape differs between versions.

    3.x `predict` returns a list of dicts with parallel `rec_texts`/`rec_scores`
    arrays; 2.x `ocr` returns nested [[box, (text, score)], ...] per image.
    """
    lines: list[dict] = []
    if not result:
        return lines

    for page in result:
        if isinstance(page, dict):
            texts = page.get("rec_texts") or []
            scores = page.get("rec_scores") or []
            boxes = page.get("rec_polys") or page.get("dt_polys") or []
            for i, text in enumerate(texts):
                if not text:
                    continue
                lines.append({
                    "text": str(text).strip(),
                    "confidence": float(scores[i]) if i < len(scores) else 0.0,
                    "box": _box_to_list(boxes[i]) if i < len(boxes) else None,
                })
            continue

        if not page:
            continue
        for entry in page:
            try:
                box, (text, score) = entry[0], entry[1]
            except (TypeError, ValueError, IndexError):
                continue
            if not text:
                continue
            lines.append({
                "text": str(text).strip(),
                "confidence": float(score),
                "box": _box_to_list(box),
            })
    return lines


def _box_to_list(box):
    if box is None:
        return None
    if isinstance(box, np.ndarray):
        return box.astype(int).tolist()
    return [[int(round(c)) for c in point] for point in box]


def _unpack(item) -> tuple[Path, float, float, dict]:
    """Accept a board dict from the Phase 2 cache, or a bare image path."""
    if isinstance(item, dict):
        path = Path(item["path"])
        start = float(item.get("timestamp", 0.0))
        end = float(item.get("end", start))
        meta = {"board_index": item.get("index")}
        return path, start, end, meta
    return Path(item), 0.0, 0.0, {}
