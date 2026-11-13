"""Diagram expert: keep the picture, and whatever text is written on it.

A ray diagram or a graph cannot be turned into a sentence without losing the
thing that makes it useful, so this expert does not try. It keeps the image for
the notes to embed, and extracts two things around it:

- **labels** - diagrams are covered in short text (axis names, "F", "2F", "object",
  angle marks). Those are run through the printed-text reader, because they are
  what lets a later phase say *which* diagram this is.
- **a caption** - one line describing it. The honest default is to build that
  from what the lecturer was saying at the time, which the fusion layer supplies;
  an LLM caption is optional and off unless configured.
"""

from __future__ import annotations

import logging
from pathlib import Path

from lecturelens.experts.base import Expert, ExpertOutput
from lecturelens.experts.ocr_printed import PrintedTextExpert, _unpack

log = logging.getLogger(__name__)


class DiagramExpert(Expert):
    """Keeps the crop, reads any labels on it, and records a caption slot."""

    name = "diagram"
    modality = "diagram"

    def __init__(
        self,
        read_labels: bool = True,
        caption: bool = True,
        device: str = "cpu",
        min_label_confidence: float = 0.5,
    ):
        self.read_labels = read_labels
        self.caption = caption
        self.device = device
        self.min_label_confidence = min_label_confidence
        self._text_reader = None

    def process(self, item) -> ExpertOutput:
        path, start, end, meta_in = _unpack(item)

        labels: list[dict] = []
        if self.read_labels:
            if self._text_reader is None:
                self._text_reader = PrintedTextExpert(
                    min_confidence=self.min_label_confidence, device=self.device
                )
            # Reading order matters here too: these labels are now part of the
            # board's text, and PaddleOCR returns detections in its own order.
            from lecturelens.experts.ocr_printed import reading_order

            labels = reading_order([
                line for line in self._text_reader.read(path)
                if line["confidence"] >= self.min_label_confidence
            ])

        label_text = ", ".join(line["text"] for line in labels)
        # Confidence here describes the *labels*, not the diagram: the image
        # itself is kept verbatim and cannot be wrong.
        confidence = (
            sum(line["confidence"] for line in labels) / len(labels) if labels else 0.5
        )

        return ExpertOutput(
            modality="diagram",
            content={
                "image": str(path),
                "labels": [line["text"] for line in labels],
                # Filled by the fusion layer from the speech at this timestamp,
                # which is better grounded than guessing from pixels.
                "caption": None,
                "caption_source": "pending_fusion" if self.caption else "none",
            },
            confidence=float(confidence),
            start=start,
            end=end,
            meta={
                **meta_in,
                "engine": "diagram_keep",
                "label_lines": labels,
                "label_text": label_text,
                "image": str(path),
            },
        )
