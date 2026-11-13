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
            # Document orientation and unwarping must be off. Those models are
            # built for scanned pages, and on a small wide crop from a slide
            # they decide the page is rotated: PaddleOCR then recognises the
            # text correctly but returns its boxes in the rotated frame, with x
            # and y swapped. Measured on one region of the reference deck, a
            # 475x124 crop came back with boxes of 70x462, which made sorting
            # into reading order meaningless and joined a two-line bullet
            # backwards - "size as the object. / The image is same".
            modern = {
                "use_textline_orientation": self.use_angle_cls,
                "use_doc_orientation_classify": False,
                "use_doc_unwarping": False,
            }
            # PaddleOCR's constructor keywords have shifted across versions;
            # try the modern spelling, then drop the newer flags, then 2.x.
            try:
                _ENGINE = PaddleOCR(**base, **modern)
            except (TypeError, ValueError):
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

        kept = reading_order(
            [line for line in lines if line["confidence"] >= self.min_confidence]
        )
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
        return _repair_transposed_boxes(_normalise_paddle_result(result), path)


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


def _repair_transposed_boxes(lines: list[dict], path) -> list[dict]:
    """Swap x and y back when PaddleOCR returned boxes in a rotated frame.

    A safety net behind the constructor flags, which are version-dependent and
    may silently not apply. The test is geometric and unambiguous: a detection
    cannot be taller than the image it was found in, so if boxes only fit after
    transposing, they were transposed.

    Without this, a wrong box ordering is worse than no box at all - it sorts
    confidently into the wrong reading order.
    """
    boxed = [line for line in lines if line.get("box")]
    if not boxed:
        return lines

    try:
        import cv2

        image = cv2.imread(str(path))
        if image is None:
            return lines
        height, width = image.shape[:2]
    except Exception:                                  # pragma: no cover
        return lines

    def exceeds(box, limit, axis):
        return max(point[axis] for point in box) > limit * 1.05

    as_is = sum(1 for line in boxed if exceeds(line["box"], height, 1))
    swapped = sum(1 for line in boxed if exceeds(line["box"], width, 0))
    if as_is == 0 or swapped >= as_is:
        return lines

    log.debug("repairing %d transposed box(es) from %s", as_is, path)
    for line in boxed:
        line["box"] = [[point[1], point[0]] for point in line["box"]]
    return lines


def reading_order(lines: list[dict], line_tolerance: float = 0.6) -> list[dict]:
    """Sort detected lines top-to-bottom, then left-to-right.

    PaddleOCR returns detections in its own order, not in reading order, and
    joining them as they arrive silently scrambles multi-line text: on the
    reference deck a two-line bullet came back as "size as the object. / The
    image is same". The words were all correct, so nothing looked broken - but
    against the transcription it scored 48.6% CER purely from ordering, and the
    notes would have carried the sentence backwards.

    Lines whose vertical centres are within `line_tolerance` of a text height
    count as the same row and are then ordered by x, so side-by-side columns
    inside one region do not interleave.
    """
    placed = [line for line in lines if line.get("box")]
    if len(placed) < 2:
        return list(lines)

    def centre_y(line):
        return sum(point[1] for point in line["box"]) / len(line["box"])

    def left_x(line):
        return min(point[0] for point in line["box"])

    def height(line):
        ys = [point[1] for point in line["box"]]
        return max(1.0, max(ys) - min(ys))

    typical = sorted(height(line) for line in placed)[len(placed) // 2]
    ordered = sorted(placed, key=centre_y)

    rows: list[list[dict]] = [[ordered[0]]]
    for line in ordered[1:]:
        if abs(centre_y(line) - centre_y(rows[-1][-1])) <= line_tolerance * typical:
            rows[-1].append(line)
        else:
            rows.append([line])

    out: list[dict] = []
    for row in rows:
        out.extend(sorted(row, key=left_x))
    # Detections with no box keep their original relative position at the end
    # rather than being dropped.
    out.extend(line for line in lines if not line.get("box"))
    return out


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
