"""Tests for the board router and the routing decision it produces.

CLIP itself is not loaded here - downloading a 150M-parameter model would make
the suite slow and dependent on the network. What is tested is everything
around it: the decision object the rest of the pipeline consumes, the
fall-through when a fine-tuned checkpoint does not exist yet, and the
frame-level roll-up that turns per-region labels back into one label per board.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from lecturelens.config import load_config
from lecturelens.routers.board_router import (
    LABELS,
    BoardRouter,
    ClipBoardRouter,
    MobileNetBoardRouter,
    RoutingDecision,
    _to_pil,
    build_router,
)
from lecturelens.stages.ocr import _rollup


class FakeRouter(BoardRouter):
    """A router with scores we choose, so `predict` can be tested on its own."""

    name = "fake"

    def __init__(self, scores, **kwargs):
        super().__init__(**kwargs)
        self._scores = scores

    def predict_scores(self, image):
        return self._scores


# ------------------------------------------------------------------- decisions

def test_predict_picks_the_highest_scoring_label():
    router = FakeRouter({"printed": 0.1, "handwriting": 0.7,
                         "equation": 0.1, "diagram": 0.1})
    decision = router.predict("ignored")
    assert decision.label == "handwriting"
    assert decision.confidence == pytest.approx(0.7)
    assert decision.router == "fake"


def test_low_confidence_is_flagged_ambiguous():
    """Ambiguity is the signal to run two experts and compare.

    Without it one bad routing decision loses a board outright, which is a much
    more expensive mistake than running a second OCR pass on a few crops.
    """
    router = FakeRouter({"printed": 0.3, "handwriting": 0.28,
                         "equation": 0.22, "diagram": 0.2},
                        min_confidence=0.35)
    assert router.predict("ignored").ambiguous


def test_confident_decisions_are_not_ambiguous():
    router = FakeRouter({"printed": 0.9, "handwriting": 0.05,
                         "equation": 0.03, "diagram": 0.02},
                        min_confidence=0.35)
    assert not router.predict("ignored").ambiguous


def test_runners_up_are_ordered_and_exclude_the_winner():
    decision = RoutingDecision(
        label="equation", confidence=0.4,
        scores={"equation": 0.4, "handwriting": 0.35,
                "printed": 0.2, "diagram": 0.05},
    )
    assert decision.runners_up == ["handwriting", "printed", "diagram"]


def test_decision_round_trips_through_a_dict():
    decision = RoutingDecision(label="diagram", confidence=0.5,
                               scores={"diagram": 0.5}, ambiguous=True)
    assert RoutingDecision.from_dict(decision.to_dict()) == decision


def test_scores_are_rounded_for_the_cache():
    router = FakeRouter({"printed": 0.123456789, "handwriting": 0.3,
                         "equation": 0.3, "diagram": 0.276543211})
    for value in router.predict("x").scores.values():
        assert len(str(value).split(".")[-1]) <= 4


# ---------------------------------------------------------------- construction

def test_zero_shot_is_built_when_the_config_asks_for_it():
    """This asserted that the shipped config *defaults* to zero-shot, which
    pinned a test to a config value rather than to behaviour: switching the
    shipped default to the fine-tuned router broke it although nothing it
    meant to test had changed. It now sets the version it is about."""
    config = load_config()
    config.data["board_router"]["version"] = "clip_zero_shot"
    router = build_router(config, device="cpu")
    assert isinstance(router, ClipBoardRouter)
    assert router.labels == LABELS


def test_the_shipped_config_names_a_router_that_can_be_built():
    """Whichever version config.yaml ships has to be usable. An unknown name,
    or mobilenet_v3 without its checkpoint beside it, would route every
    lecture through a silent fallback."""
    config = load_config()
    version = config.get("board_router.version")
    assert version in {"clip_zero_shot", "mobilenet_v3"}
    if version == "mobilenet_v3":
        checkpoint = Path(config.get("board_router.mobilenet_checkpoint"))
        assert checkpoint.exists(), (
            f"config.yaml selects mobilenet_v3 but {checkpoint} is missing, "
            "so every run would quietly fall back to CLIP"
        )


def test_build_router_falls_back_when_no_checkpoint_exists(tmp_path):
    """A fresh clone must run before anything has been trained."""
    config = load_config()
    config.data["board_router"]["version"] = "mobilenet_v3"
    config.data["board_router"]["mobilenet_checkpoint"] = str(tmp_path / "absent.pt")
    assert isinstance(build_router(config, device="cpu"), ClipBoardRouter)


def test_mobilenet_router_reports_a_missing_checkpoint_clearly(tmp_path):
    router = MobileNetBoardRouter(tmp_path / "nope.pt", device="cpu")
    with pytest.raises(FileNotFoundError, match="board-router checkpoint"):
        router._load()


def test_single_prompt_per_label_is_accepted():
    """config.yaml allows one prompt per class for brevity.

    Pins the version: this is about CLIP's prompt handling, and the shipped
    config now selects the fine-tuned router, which has no prompts at all.
    """
    config = load_config()
    config.data["board_router"]["version"] = "clip_zero_shot"
    config.data["board_router"]["prompts"] = {label: f"a {label}" for label in LABELS}
    router = build_router(config, device="cpu")
    assert all(isinstance(v, list) for v in router.prompts.values())


# ------------------------------------------------------------------ image input

def test_to_pil_accepts_an_opencv_array():
    array = np.zeros((10, 20, 3), np.uint8)
    array[:, :, 2] = 255                      # red in BGR
    image = _to_pil(array)
    assert image.size == (20, 10)
    assert image.convert("RGB").getpixel((0, 0)) == (255, 0, 0), "BGR must become RGB"


def test_to_pil_accepts_a_greyscale_array():
    assert _to_pil(np.zeros((5, 7), np.uint8)).size == (7, 5)


def test_to_pil_accepts_a_path(tmp_path):
    import cv2

    path = tmp_path / "crop.png"
    cv2.imwrite(str(path), np.full((8, 9, 3), 128, np.uint8))
    assert _to_pil(path).size == (9, 8)


# --------------------------------------------------------------------- roll-up

def test_rollup_is_weighted_by_area_not_by_count():
    """A slide with one big figure and four captions is a diagram slide."""
    label, share = _rollup([
        ("diagram", 0.60),
        ("printed", 0.05), ("printed", 0.05),
        ("printed", 0.05), ("printed", 0.05),
    ])
    assert label == "diagram"
    assert share == pytest.approx(0.75, abs=0.01)


def test_rollup_of_nothing_is_empty():
    assert _rollup([]) == ("", 0.0)


def test_rollup_sums_regions_of_the_same_class():
    label, share = _rollup([("equation", 0.2), ("equation", 0.3), ("printed", 0.4)])
    assert label == "equation"
    assert share == pytest.approx(0.5 / 0.9, abs=0.01)
