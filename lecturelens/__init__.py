"""LectureLens: multi-expert multimodal lecture understanding."""

__version__ = "0.1.0"

from lecturelens.experts.base import Expert, ExpertOutput, MODALITIES

__all__ = ["Expert", "ExpertOutput", "MODALITIES", "__version__"]
