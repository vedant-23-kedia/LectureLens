"""The interface every expert in LectureLens implements.

Experts are the leaves of the pipeline: a router decides which expert handles an
item, the expert returns an ExpertOutput, and the fusion layer merges outputs
from both branches using their timestamps and confidences. Keeping one interface
means an expert can be swapped (PaddleOCR -> vision LLM) or evaluated on its own
without touching anything else.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field, asdict
from typing import Any, Iterable

# Modalities an ExpertOutput may carry. The board router emits one of the four
# visual ones; the speech branch emits "speech"; "text" covers derived products
# such as notes or quiz items.
MODALITIES = (
    "speech",
    "printed",
    "handwriting",
    "equation",
    "diagram",
    "text",
)


@dataclass
class ExpertOutput:
    """One unit of work produced by one expert, anchored in video time."""

    modality: str
    content: Any
    confidence: float
    start: float
    end: float
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.modality not in MODALITIES:
            raise ValueError(
                f"unknown modality {self.modality!r}; expected one of {MODALITIES}"
            )
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence must be in [0, 1], got {self.confidence}")
        if self.end < self.start:
            raise ValueError(f"end ({self.end}) precedes start ({self.start})")

    @property
    def duration(self) -> float:
        return self.end - self.start

    def overlaps(self, start: float, end: float) -> bool:
        """True if this output's time span intersects [start, end).

        The fusion layer uses this to attach board items to transcript sections.
        """
        return self.start < end and start < self.end

    def to_dict(self) -> dict:
        """JSON-friendly form, for the per-video cache."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "ExpertOutput":
        return cls(**data)


class Expert(ABC):
    """Base class for every expert.

    Subclasses set `name` and implement `process`. Models should be loaded lazily
    (on first `process`, not in `__init__`) so that constructing the pipeline
    stays cheap and `--help` never pulls a checkpoint off disk.
    """

    name: str = "expert"
    modality: str = "text"

    @abstractmethod
    def process(self, item: Any) -> ExpertOutput:
        """Handle one item (a transcript section, a board crop, ...)."""

    def process_batch(self, items: Iterable[Any]) -> list[ExpertOutput]:
        """Default batch path: one item at a time.

        Experts with a real batched backend (TrOCR, embeddings) should override
        this for speed.
        """
        return [self.process(item) for item in items]

    def __repr__(self) -> str:
        return f"<{type(self).__name__} name={self.name!r} modality={self.modality!r}>"
