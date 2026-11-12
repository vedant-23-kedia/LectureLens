"""Tests for board preprocessing: crop, de-person, contrast, polarity."""

import numpy as np
import pytest

pytest.importorskip("cv2")

from lecturelens.vision.board_preprocess import (  # noqa: E402
    apply_clahe,
    detect_board_region,
    invert,
    is_dark_board,
    person_mask_from_background,
    preprocess_board,
    remove_person,
)
from tests.synthetic_video import BOARD_BOX, BOARD_COLOR, ROOM_COLOR  # noqa: E402


def board_frame(width=640, height=360, with_text=True):
    """A dark board set inside a lighter room, as the synthetic video draws it."""
    import cv2

    frame = np.full((height, width, 3), ROOM_COLOR, dtype=np.uint8)
    x0, y0, x1, y1 = BOARD_BOX
    frame[y0:y1, x0:x1] = BOARD_COLOR
    if with_text:
        for line in range(4):
            cv2.putText(
                frame, f"line {line}: xxxxxxxx", (x0 + 25, y0 + 45 + line * 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (235, 240, 235), 2, cv2.LINE_AA,
            )
    return frame


# -------------------------------------------------------------------- 1. crop

def test_the_board_is_found_inside_the_room():
    x0, y0, x1, y1 = detect_board_region(board_frame())
    true_x0, true_y0, true_x1, true_y1 = BOARD_BOX
    # Within a small margin either way - the function pads deliberately.
    assert abs(x0 - true_x0) < 30 and abs(y0 - true_y0) < 30
    assert abs(x1 - true_x1) < 30 and abs(y1 - true_y1) < 30


def test_a_full_frame_board_is_left_alone():
    """A slide recording fills the frame; cropping it would be wrong."""
    frame = np.full((360, 640, 3), (240, 240, 240), dtype=np.uint8)
    assert detect_board_region(frame) == (0, 0, 640, 360)


def test_noise_falls_back_to_the_whole_frame():
    """Cropping wrongly is worse than not cropping."""
    rng = np.random.default_rng(0)
    noise = rng.integers(0, 255, (360, 640, 3), dtype=np.uint8)
    assert detect_board_region(noise) == (0, 0, 640, 360)


# --------------------------------------------------------------- 2. de-person

def test_a_large_solid_blob_is_treated_as_a_person():
    background = board_frame()
    target = background.copy()
    target[100:280, 250:330] = (30, 30, 120)      # a person-shaped slab

    mask = person_mask_from_background(target, background)
    assert mask is not None
    assert mask[200, 290], "the blob itself must be masked"
    assert not mask[60, 100], "untouched board must not be"


def test_thin_writing_is_not_treated_as_a_person():
    """Fresh writing also differs from the background; shape tells them apart."""
    import cv2

    background = board_frame(with_text=False)
    target = background.copy()
    cv2.putText(
        target, "new line of writing here", (110, 200),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (235, 240, 235), 2, cv2.LINE_AA,
    )
    assert person_mask_from_background(target, background) is None


def test_a_wide_solid_bar_is_not_a_person():
    """Late-written text merges into a wide solid bar under morphology.

    It is big and solid, so only the aspect test keeps it: a standing lecturer
    is at least as tall as they are wide, a line of writing is far wider.
    Without this, writing added late in a board state was masked and erased.
    """
    background = board_frame(with_text=False)
    target = background.copy()
    target[200:216, 120:520] = (235, 240, 235)    # a text line's worth of chalk
    assert person_mask_from_background(target, background) is None


def test_a_tall_slab_is_still_a_person():
    background = board_frame(with_text=False)
    target = background.copy()
    target[90:290, 260:330] = (30, 30, 120)
    mask = person_mask_from_background(target, background)
    assert mask is not None and mask[200, 295]


def test_an_unchanged_frame_has_nobody_in_it():
    frame = board_frame()
    assert person_mask_from_background(frame, frame) is None


def test_remove_person_fills_from_what_the_board_really_looked_like():
    clean = board_frame()
    occluded = clean.copy()
    occluded[100:280, 250:330] = (30, 30, 120)

    restored, fraction = remove_person(occluded, [clean, clean, clean])
    assert fraction > 0
    # The filled region should match the real board, not an invented guess.
    difference = np.abs(
        restored[100:280, 250:330].astype(int) - clean[100:280, 250:330].astype(int)
    ).mean()
    assert difference < 10


def test_background_colour_is_the_board_surface_not_the_writing():
    """Writing covers little of a board, so the median lands on the surface."""
    from lecturelens.vision.board_preprocess import board_background_colour

    colour = board_background_colour(board_frame())
    assert np.allclose(colour, BOARD_COLOR, atol=12), colour


def test_background_colour_ignores_the_excluded_region():
    from lecturelens.vision.board_preprocess import board_background_colour

    frame = board_frame(with_text=False)
    frame[:100, :] = (0, 0, 255)                 # a big red band to exclude
    exclude = np.zeros(frame.shape[:2], dtype=bool)
    exclude[:100, :] = True

    colour = board_background_colour(frame, exclude=exclude)
    assert np.allclose(colour, BOARD_COLOR, atol=12), colour


def test_differencing_alone_cannot_see_a_motionless_lecturer():
    """Documents the hard limit, which is why a segmentation model is configured.

    Someone who never moves during a whole board state appears identically in
    the target and in the background median built from it, so there is no
    difference to find. On the reference lecture the presenter stands on the
    left throughout and was detected in the background median at 17.5%.
    Differencing returns nothing here; `board_preprocess.person_model_path`
    (MediaPipe) is what handles this case, and the board behind them was never
    observed either way.
    """
    clean = board_frame(with_text=False)
    occluded = clean.copy()
    occluded[90:290, 120:260] = (30, 30, 120)
    neighbours = [occluded.copy() for _ in range(4)]

    restored, fraction = remove_person(occluded, neighbours)
    assert fraction == 0.0
    assert np.array_equal(restored, occluded), "nothing detected, nothing changed"


def test_partial_overlap_leaves_only_edge_strips_which_are_not_a_person():
    """A lecturer who shifts only slightly is still invisible to differencing.

    The median stays contaminated across the overlapping core, so the only
    difference is a thin strip down each edge - correctly rejected by the size
    and shape filters rather than being treated as a person. Flattening a
    contaminated fill is therefore reachable only through the segmentation
    model, and is verified on the real lecture rather than here: a coloured
    rectangle will never trip a person segmenter.
    """
    clean = board_frame(with_text=False)
    occluded = clean.copy()
    occluded[90:290, 120:260] = (30, 30, 120)

    neighbours = []
    for shift in (-8, -4, 4, 8):
        other = clean.copy()
        other[90:290, 120 + shift : 260 + shift] = (30, 30, 120)
        neighbours.append(other)

    background = np.median(np.stack(neighbours), axis=0).astype(np.uint8)
    assert person_mask_from_background(occluded, background) is None


def test_remove_person_without_neighbours_is_a_no_op():
    """With nothing to fill from, leaving the frame alone is the safe choice."""
    frame = board_frame()
    out, fraction = remove_person(frame, [])
    assert fraction == 0.0
    assert np.array_equal(out, frame)


def test_mismatched_neighbour_shapes_are_ignored():
    frame = board_frame()
    out, fraction = remove_person(frame, [np.zeros((10, 10, 3), dtype=np.uint8)])
    assert fraction == 0.0
    assert np.array_equal(out, frame)


# --------------------------------------------------------------- 3/4 contrast

def test_a_blackboard_is_recognised_as_dark():
    assert is_dark_board(board_frame())


def test_a_whiteboard_is_not():
    frame = np.full((360, 640, 3), 235, dtype=np.uint8)
    frame[100:120, 100:400] = 20          # a little dark writing
    assert not is_dark_board(frame)


def test_inverting_twice_returns_the_original():
    frame = board_frame()
    assert np.array_equal(invert(invert(frame)), frame)


def test_clahe_preserves_shape_and_type():
    frame = board_frame()
    out = apply_clahe(frame)
    assert out.shape == frame.shape and out.dtype == frame.dtype


def test_clahe_raises_local_contrast():
    """Faint writing should stand out more against its background afterwards.

    Measured locally, not as global std: CLAHE equalises *within* tiles, so it
    deliberately flattens a smooth global gradient. Global spread is the wrong
    thing to ask of a local operator.
    """
    frame = np.full((360, 640, 3), 90, dtype=np.uint8)
    frame[150:170, 100:540] = 115            # faint chalk, barely above the board

    def separation(image) -> float:
        gray = image[:, :, 0].astype(float)
        return abs(gray[150:170, 100:540].mean() - gray[20:60, 100:540].mean())

    assert separation(apply_clahe(frame)) > separation(frame)


# ------------------------------------------------------------ whole pipeline

def test_pipeline_produces_a_light_background_at_the_target_width():
    processed, meta = preprocess_board(board_frame(), target_width=1200)

    assert meta["inverted"] is True, "a dark board must be flipped for OCR"
    assert meta["cropped"] is True
    assert processed.shape[1] == 1200
    assert processed.mean() > 127, "OCR expects dark text on a light background"


def test_pipeline_steps_can_each_be_switched_off():
    _, meta = preprocess_board(
        board_frame(), crop_board=False, remove_lecturer=False,
        auto_invert=False, clahe_clip_limit=0, target_width=0,
    )
    assert meta["inverted"] is False
    assert "clahe" not in meta
    assert meta["final_shape"] == meta["original_shape"]


def test_pipeline_removes_the_lecturer_when_neighbours_are_given():
    clean = board_frame()
    occluded = clean.copy()
    occluded[100:280, 250:330] = (30, 30, 120)

    _, meta = preprocess_board(occluded, neighbours=[clean, clean], target_width=0)
    assert meta["person_removed"] is True
    assert meta["person_fraction"] > 0
