"""Handwriting expert: TrOCR, line by line.

TrOCR is a *recognition* model, not a detector: it reads one line of handwriting
at a time and has no idea where the lines are. So this expert has to segment the
image into lines itself before TrOCR can do anything useful - handing it a whole
board returns a single garbled sentence.

Lines are found by horizontal projection: ink is counted per row, and the
troughs between peaks are the gaps between lines. That is a classical document
-analysis method and it suits a board well, where writing is roughly horizontal
and separated by clear blank bands.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from lecturelens.experts.base import Expert, ExpertOutput
from lecturelens.experts.ocr_printed import _unpack

log = logging.getLogger(__name__)


def ink_profile(gray: np.ndarray) -> np.ndarray:
    """Ink per row, after binarising so the measure is of marks not brightness."""
    import cv2

    binary = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 15
    )
    # Ink must be the minority class; invert if the threshold picked the surface.
    if binary.mean() > 127:
        binary = 255 - binary
    return (binary > 0).sum(axis=1).astype(np.float32)


def segment_lines(
    image,
    min_line_height: int = 12,
    min_ink_fraction: float = 0.02,
    pad: int = 6,
) -> list[tuple[int, int]]:
    """Find text lines as (y0, y1) row ranges via horizontal projection.

    A row counts as part of a line when its ink exceeds `min_ink_fraction` of
    the widest row's ink. Runs shorter than `min_line_height` are discarded as
    speckle, and each line is padded slightly so ascenders and descenders are
    not clipped - TrOCR is sensitive to tight crops.
    """
    import cv2

    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    profile = ink_profile(gray)
    if profile.max() <= 0:
        return []

    threshold = max(1.0, min_ink_fraction * float(profile.max()))
    active = profile > threshold

    lines: list[tuple[int, int]] = []
    start = None
    for row, is_active in enumerate(active):
        if is_active and start is None:
            start = row
        elif not is_active and start is not None:
            if row - start >= min_line_height:
                lines.append((start, row))
            start = None
    if start is not None and len(active) - start >= min_line_height:
        lines.append((start, len(active)))

    height = gray.shape[0]
    return [
        (max(0, y0 - pad), min(height, y1 + pad)) for y0, y1 in lines
    ]


class HandwritingExpert(Expert):
    """Reads handwriting with TrOCR, one detected line at a time."""

    name = "handwriting"
    modality = "handwriting"

    def __init__(
        self,
        model_name: str = "microsoft/trocr-base-handwritten",
        batch_size: int = 8,
        device: str = "cpu",
        max_lines: int = 24,
    ):
        self.model_name = model_name
        self.batch_size = batch_size
        self.device = device
        self.max_lines = max_lines
        self._model = None
        self._processor = None

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel

        log.info("loading TrOCR %s on %s", self.model_name, self.device)
        self._processor = TrOCRProcessor.from_pretrained(self.model_name)
        self._model = VisionEncoderDecoderModel.from_pretrained(self.model_name)
        self._model.to(self.device).eval()
        self._torch = torch

    def process(self, item) -> ExpertOutput:
        import cv2

        path, start, end, meta_in = _unpack(item)
        image = cv2.imread(str(path))
        if image is None:
            raise FileNotFoundError(f"could not read board image: {path}")

        boxes = segment_lines(image)
        if len(boxes) > self.max_lines:
            # Keep the tallest lines: speckle produces many thin runs, and a
            # 15-minute lecture should not spend minutes on noise.
            boxes = sorted(
                sorted(boxes, key=lambda b: b[1] - b[0], reverse=True)[: self.max_lines]
            )

        texts, scores = self.read_lines(image, boxes)
        content = "\n".join(t for t in texts if t)
        confidence = float(np.mean(scores)) if scores else 0.0

        return ExpertOutput(
            modality="handwriting",
            content=content,
            confidence=confidence,
            start=start,
            end=end,
            meta={
                **meta_in,
                "engine": "trocr",
                "model": self.model_name,
                "lines": [
                    {"text": t, "confidence": round(float(s), 4), "box": [int(y0), int(y1)]}
                    for t, s, (y0, y1) in zip(texts, scores, boxes)
                ],
                "lines_detected": len(boxes),
                "image": str(path),
            },
        )

    def read_lines(self, image, boxes) -> tuple[list[str], list[float]]:
        """Run TrOCR over each line crop, in batches."""
        if not boxes:
            return [], []

        self._load()
        from PIL import Image

        crops = []
        for y0, y1 in boxes:
            crop = image[y0:y1]
            if crop.size == 0:
                continue
            crops.append(Image.fromarray(crop[:, :, ::-1]).convert("RGB"))

        texts: list[str] = []
        scores: list[float] = []
        for offset in range(0, len(crops), self.batch_size):
            batch = crops[offset : offset + self.batch_size]
            pixel_values = self._processor(
                images=batch, return_tensors="pt"
            ).pixel_values.to(self.device)

            with self._torch.no_grad():
                generated = self._model.generate(
                    pixel_values,
                    max_new_tokens=64,
                    output_scores=True,
                    return_dict_in_generate=True,
                )
            decoded = self._processor.batch_decode(
                generated.sequences, skip_special_tokens=True
            )
            texts.extend(t.strip() for t in decoded)
            scores.extend(_sequence_confidences(self._torch, generated))

        return texts, scores

    @classmethod
    def from_config(cls, config, device: str = "cpu") -> "HandwritingExpert":
        return cls(
            model_name=config.get("ocr.handwriting.model"),
            batch_size=config.get("ocr.handwriting.batch_size", 8),
            device=device,
        )


def _sequence_confidences(torch, generated) -> list[float]:
    """Per-sequence confidence as the mean token probability.

    TrOCR gives no confidence of its own, but the fusion layer needs one, so it
    is derived from the generation scores: the geometric-mean token probability,
    which is the same quantity Whisper reports as avg_logprob.
    """
    try:
        transition = torch.stack(
            [s.log_softmax(dim=-1).max(dim=-1).values for s in generated.scores],
            dim=1,
        )
    except Exception:  # pragma: no cover - defensive across transformers versions
        return [0.5] * len(generated.sequences)

    confidences = []
    for row in transition:
        finite = row[torch.isfinite(row)]
        confidences.append(float(finite.mean().exp()) if finite.numel() else 0.0)
    return confidences
