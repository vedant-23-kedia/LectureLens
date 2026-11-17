"""Tests for the GPU memory guard.

Three bugs in this project were the GPU failing quietly: pix2tex refusing CUDA
because of a default flag, Whisper reporting itself loaded and then crashing on
a missing DLL, and three OCR models filling a 4 GB card after which pix2tex
waited sixteen minutes for memory that was never coming. These pin the part
that is meant to make the next one loud instead of silent.
"""

from __future__ import annotations

import pytest

from lecturelens import gpu


class FakeCuda:
    """Stand-in for torch.cuda with the free/total we choose."""

    def __init__(self, free_mb, total_mb=4096.0, present=True):
        self.free = free_mb * 1e6
        self.total = total_mb * 1e6
        self.present = present

    def is_available(self):
        return self.present

    def mem_get_info(self):
        return self.free, self.total


def patch_cuda(monkeypatch, fake):
    import sys
    import types

    torch = types.ModuleType("torch")
    torch.cuda = fake
    monkeypatch.setitem(sys.modules, "torch", torch)


def test_a_model_that_fits_keeps_the_gpu(monkeypatch):
    patch_cuda(monkeypatch, FakeCuda(free_mb=3000))
    assert gpu.device_for("handwriting", "cuda") == "cuda"


def test_a_model_that_does_not_fit_goes_to_the_cpu(monkeypatch):
    """The stall case: a card with almost nothing free. Slower is a result;
    waiting forever is not."""
    patch_cuda(monkeypatch, FakeCuda(free_mb=150))
    assert gpu.device_for("handwriting", "cuda") == "cpu"


def test_the_downgrade_is_logged(monkeypatch, caplog):
    """A silent fallback looks exactly like a mysteriously slow GPU, which is
    the trap this project has fallen into more than once."""
    import logging

    patch_cuda(monkeypatch, FakeCuda(free_mb=150))
    with caplog.at_level(logging.WARNING):
        gpu.device_for("handwriting", "cuda")
    assert any("cpu" in r.message.lower() for r in caplog.records)


def test_headroom_is_required_not_just_a_bare_fit(monkeypatch):
    """A card filled to its last megabyte is where the stall happened: CUDA
    contexts and workspaces need more than the weights alone."""
    cost = gpu.EXPERT_COST_MB["equation"]
    patch_cuda(monkeypatch, FakeCuda(free_mb=cost + 10))
    assert gpu.device_for("equation", "cuda") == "cpu"
    patch_cuda(monkeypatch, FakeCuda(free_mb=cost + gpu.RESERVE_MB + 10))
    assert gpu.device_for("equation", "cuda") == "cuda"


def test_asking_for_the_cpu_is_left_alone(monkeypatch):
    patch_cuda(monkeypatch, FakeCuda(free_mb=3000))
    assert gpu.device_for("printed", "cpu") == "cpu"


def test_no_cuda_device_means_cpu(monkeypatch):
    patch_cuda(monkeypatch, FakeCuda(free_mb=0, present=False))
    assert gpu.device_for("printed", "cuda") == "cpu"


def test_every_ocr_expert_has_a_cost():
    """An expert missing from the table would be sized by a guess, and the
    guess decides whether it loads onto a full card."""
    assert set(gpu.EXPERT_COST_MB) == {"printed", "handwriting", "equation",
                                       "diagram"}


def test_release_drops_the_model_reference():
    class Expert:
        def __init__(self):
            self._model = object()

    expert = Expert()
    gpu.release(expert)
    assert expert._model is None


def test_release_survives_an_object_with_no_model():
    gpu.release(object(), None)        # must not raise


def test_memory_reports_zero_without_cuda(monkeypatch):
    patch_cuda(monkeypatch, FakeCuda(free_mb=0, present=False))
    assert gpu.memory_mb() == (0.0, 0.0)
    assert gpu.fits(100) is False
