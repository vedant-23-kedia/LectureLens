"""Keeping the GPU path honest about memory.

Three bugs in this project have been the GPU failing quietly. pix2tex refused
CUDA because of a default flag and merely ran slowly. Whisper reported itself
loaded on CUDA and then crashed mid-lecture on a missing DLL. And the OCR
stage filled a 4 GB card with three resident models, after which pix2tex sat
waiting sixteen minutes for memory that was never coming - no exception, no
message, a process that looked busy and was not.

The pattern is the problem: a GPU that cannot do the work should say so and
step aside, not stall. So this module does two things.

**It says what memory there is**, before and after each model loads, so a log
answers the question instead of someone sampling nvidia-smi by hand.

**It decides whether a model will fit**, and reports when it will not, so the
caller can put that one expert on the CPU. A lecture read slowly is a lecture
read; a lecture that hangs is nothing.

Nothing here is a substitute for using less memory. Releasing a model when its
work is finished is the actual fix, and `release` is how.
"""

from __future__ import annotations

import logging

log = logging.getLogger(__name__)

#: Headroom to leave free after a model loads. CUDA contexts, cuDNN workspaces
#: and fragmentation all take more than the weights alone, and a card filled
#: to the last megabyte is where the stall happened.
RESERVE_MB = 400

#: Rough resident cost of each OCR expert, measured on this project's models.
#: Approximations on purpose: the decision is "will this fit", not accounting.
EXPERT_COST_MB = {
    "printed": 700,        # PaddleOCR: detection + recognition + orientation
    "handwriting": 1400,   # TrOCR base
    "equation": 700,       # pix2tex, plus its image resizer
    "diagram": 50,         # crops and captions; no heavy model
}


def available() -> bool:
    """Is a usable CUDA device present?"""
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:                                      # noqa: BLE001
        return False


def memory_mb() -> tuple[float, float]:
    """-> (free, total) megabytes on the current device, or (0, 0)."""
    try:
        import torch

        if not torch.cuda.is_available():
            return 0.0, 0.0
        free, total = torch.cuda.mem_get_info()
        return free / 1e6, total / 1e6
    except Exception:                                      # noqa: BLE001
        return 0.0, 0.0


def log_memory(moment: str) -> None:
    """Record what the card looks like right now.

    Called around every model load, so a stall leaves a trail saying the
    memory ran out rather than requiring someone to catch it live.
    """
    free, total = memory_mb()
    if total:
        log.info("gpu %s: %.0f MB free of %.0f MB", moment, free, total)


def fits(cost_mb: float, reserve_mb: float = RESERVE_MB) -> bool:
    """Will a model of roughly this size fit, with headroom to work in?"""
    free, total = memory_mb()
    if not total:
        return False
    return free >= cost_mb + reserve_mb


def device_for(name: str, requested: str, cost_mb: float | None = None) -> str:
    """The device an expert should actually use.

    Returns "cpu" when CUDA was asked for and the model will not fit. That is
    a downgrade, and it is logged as one: a silent fallback looks exactly like
    a mysteriously slow GPU, which is the trap this project has fallen into
    more than once.
    """
    if not requested.startswith("cuda"):
        return requested
    if not available():
        log.info("%s: no CUDA device, using the CPU", name)
        return "cpu"

    cost = EXPERT_COST_MB.get(name, 800) if cost_mb is None else cost_mb
    if fits(cost):
        return requested

    free, total = memory_mb()
    log.warning(
        "%s needs about %.0f MB and only %.0f MB of %.0f MB is free; "
        "running it on the CPU instead, which is slower but finishes",
        name, cost, free, total,
    )
    return "cpu"


def release(*objects) -> None:
    """Drop references to loaded models and give the memory back.

    Python collecting the Python object is not enough: the weights live in the
    CUDA caching allocator, which holds the block for reuse until it is told
    otherwise. Without the empty_cache, freeing one expert leaves the next one
    facing the same full card.
    """
    for obj in objects:
        if obj is None:
            continue
        for attribute in ("_model", "model", "_tokenizer", "tokenizer"):
            if hasattr(obj, attribute):
                try:
                    setattr(obj, attribute, None)
                except Exception:                          # noqa: BLE001
                    pass

    try:
        import gc

        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
    except Exception:                                      # noqa: BLE001
        log.debug("could not release GPU memory", exc_info=True)
