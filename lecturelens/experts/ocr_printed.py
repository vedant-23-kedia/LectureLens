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

#: One PaddleOCR per language. It used to be a single instance for the whole
#: process, which was fine while every board was English and wrong the moment
#: one might not be: a second language would silently reuse the first
#: language's recogniser.
_ENGINES: dict[str, object] = {}

#: The Devanagari Unicode block. An English recogniser cannot emit these at
#: all - its character set has no room for them - so their presence in a
#: reading proves which recogniser produced it.
_DEVANAGARI_LO, _DEVANAGARI_HI = "ऀ", "ॿ"

#: How much of a reading must be Devanagari before it counts as a Hindi
#: reading rather than a stray glyph. Low, because a mixed slide is mostly
#: Latin by character count and still needs the Devanagari recogniser.
MIN_DEVANAGARI_SHARE = 0.10

#: And how much text it must find, against the configured recogniser. A
#: model that returns a few Devanagari characters where English read a full
#: line has not found another script, it has misread - taking it would throw
#: away most of the region.
KEEP_ALTERNATE_LENGTH = 0.6


def devanagari_share(text: str) -> float:
    """What fraction of the letters in `text` are Devanagari.

    This decides which recogniser actually read a region, because PaddleOCR's
    own confidence does not. On a deck of English slides it returned 1.00 for
    "Is globalisation just a recenteconomic Spice Route Reppes system?" and
    0.91 for a line of hallucinated CJK glyphs. A confident reading and a
    correct one are different things - but a reading in a script the model
    cannot produce is unambiguous evidence either way.
    """
    letters = [c for c in str(text) if c.isalpha()]
    if not letters:
        return 0.0
    hits = sum(1 for c in letters if _DEVANAGARI_LO <= c <= _DEVANAGARI_HI)
    return hits / len(letters)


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
        also_try: tuple[str, ...] = (),
    ):
        self.lang = lang
        # Scripts to attempt when the configured one reads a region badly.
        # Indian lecture decks mix English and Hindi on the same slide often
        # enough that one language per lecture is the wrong unit; the right
        # unit is the region.
        self.also_try = tuple(a for a in also_try if a and a != lang)
        self.use_angle_cls = use_angle_cls
        self.min_confidence = min_confidence
        self.device = device
        self.enable_mkldnn = enable_mkldnn

    @property
    def engine(self):
        return self.engine_for(self.lang)

    def engine_for(self, lang: str):
        """A PaddleOCR for one language, built once and reused.

        Expensive to construct, so cached per language rather than per call -
        and per *language*, because a single shared instance meant asking for
        Hindi quietly got whatever was built first.
        """
        if lang not in _ENGINES:
            from paddleocr import PaddleOCR

            log.info("loading PaddleOCR (lang=%s)", lang)
            # oneDNN must be off. With it enabled, paddlepaddle's new PIR
            # executor raises "ConvertPirAttribute2RuntimeAttribute not support
            # pir::ArrayAttribute<pir::DoubleAttribute>" on CPU and every
            # recognition returns nothing - which looks exactly like a board
            # with no text on it rather than like a crash.
            base = {"lang": lang, "enable_mkldnn": self.enable_mkldnn}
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
                _ENGINES[lang] = PaddleOCR(**base, **modern)
            except (TypeError, ValueError):
                try:
                    _ENGINES[lang] = PaddleOCR(
                        **base, use_textline_orientation=self.use_angle_cls
                    )
                except (TypeError, ValueError):
                    _ENGINES[lang] = PaddleOCR(
                        **base, use_angle_cls=self.use_angle_cls)
        return _ENGINES[lang]

    def process(self, item) -> ExpertOutput:
        """`item` is a board dict (path + timestamp) or an image path."""
        path, start, end, meta_in = _unpack(item)
        lines, script = self.read_best(path)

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
                # Which recogniser actually produced this. Worth recording:
                # it distinguishes a board that was in Hindi from one the
                # English model merely failed on, and nothing downstream can
                # tell those apart from the text alone.
                "script": script,
                "lines": kept,
                "lines_total": len(lines),
                "lines_dropped": len(lines) - len(kept),
                "image": str(path),
            },
        )

    def read_best(self, path: str | Path) -> tuple[list[dict], str]:
        """Read a region with each configured script; keep the right one.

        PaddleOCR's confidence cannot choose between them - it reported 1.00
        on garbled English and 0.91 on hallucinated CJK - so the choice is
        made on script instead. An English recogniser has no Devanagari in its
        character set, so it *cannot* return any: a Hindi reading that
        contains Devanagari came from the Hindi model and is real, and an
        English reading of a Hindi board comes back as noise or nothing.

        The English result is preferred on ties, because most boards are
        English and the alternative is only tried where it clearly won.
        """
        attempts = [(self.lang, self.read(path, self.lang))]
        for lang in self.also_try:
            attempts.append((lang, self.read(path, lang)))

        if len(attempts) == 1:
            return attempts[0][1], attempts[0][0]

        def joined(lines) -> str:
            return " ".join(line["text"] for line in lines)

        primary_lang, primary_lines = attempts[0]
        primary_text = joined(primary_lines)
        best_lang, best_lines = primary_lang, primary_lines

        for lang, lines in attempts[1:]:
            text = joined(lines)
            # Finding Devanagari is necessary but not sufficient. A
            # recogniser that returns a few Devanagari characters where the
            # English model read a full line of English has not found another
            # script - it has misread, and taking it would throw away most of
            # the region. So the alternative must also hold its own on how
            # much it read.
            if devanagari_share(text) < MIN_DEVANAGARI_SHARE:
                continue
            if len(text) < KEEP_ALTERNATE_LENGTH * len(primary_text):
                log.debug(
                    "%s found Devanagari but read %d characters against %d; "
                    "keeping %s", lang, len(text), len(primary_text),
                    primary_lang,
                )
                continue
            if len(text) > len(joined(best_lines)) or best_lang == primary_lang:
                best_lang, best_lines = lang, lines

        if best_lang != self.lang:
            log.info("region read as %s rather than %s", best_lang, self.lang)
        return best_lines, best_lang

    def read(self, path: str | Path, lang: str | None = None) -> list[dict]:
        """-> [{text, confidence, box}] for every detected line."""
        engine = self.engine_for(lang or self.lang)
        try:
            result = engine.predict(str(path))
        except AttributeError:
            result = engine.ocr(str(path))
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
