"""Tests for choosing a clean video frame instead of repairing a board crop.

The fault: figures in the notes were crops of the OCR-preprocessed board,
which has the lecturer flattened to a flat colour and the rim of that patch
Gaussian-blurred. On one physics slide that published a soft grey ghost of a
man standing beside the ray diagram, and the review called it excessive blur.

The fix searches rather than edits, so the tests check two things: that the
box is mapped back through preprocessing correctly, and that the frame chosen
is a real one with nothing in the way.
"""

from __future__ import annotations

import numpy as np
import pytest

from lecturelens.vision.figures import (
    MAX_ASPECT,
    MIN_SIDE,
    carries_content,
)
from lecturelens.vision.source_crop import (
    FigureSource,
    clean_crop,
    region_box_in_source,
)


def board(crop_box=(0, 0, 1280, 720), final_shape=(900, 1600),
          timestamp=24.0, state_start=10.0):
    return {"crop_box": list(crop_box), "final_shape": list(final_shape),
            "original_shape": [720, 1280], "timestamp": timestamp,
            "state_start": state_start}


# ---------------------------------------------------------- mapping it back

def test_an_upscaled_box_maps_back_to_the_frame():
    """Preprocessing resized a 1280x720 frame to 1600x900, so every region
    box is 1.25x too large for the video it came from."""
    assert region_box_in_source([500, 250, 1000, 500], board(),
                                padding=0) == (400, 200, 800, 400)


def test_a_cropped_board_puts_the_offset_back():
    """The physics boards were cropped to the right of the presenter, so a
    box at x=0 on the board is at x=457 in the frame."""
    mapped = region_box_in_source(
        [0, 0, 100, 100], board(crop_box=(457, 23, 1216, 720),
                                final_shape=(900, 1600)), padding=0)
    assert mapped[0] == 457
    assert mapped[1] == 23


def test_a_full_width_box_maps_to_the_whole_crop():
    assert region_box_in_source([0, 0, 1600, 900], board(),
                                padding=0) == (0, 0, 1280, 720)


def test_the_box_is_grown_before_cropping():
    """The segmenter draws boxes tight around connected ink, which is right
    for OCR and wrong for a picture: one published figure cut the equation
    along the bottom of a slide through the middle of its characters."""
    tight = region_box_in_source([400, 200, 900, 500], board(), padding=0)
    padded = region_box_in_source([400, 200, 900, 500], board())
    assert padded[0] < tight[0] and padded[1] < tight[1]
    assert padded[2] > tight[2] and padded[3] > tight[3]


def test_a_small_box_gets_a_margin_worth_having():
    """4% of a small box is not a margin."""
    from lecturelens.vision.source_crop import MIN_PADDING
    tight = region_box_in_source([400, 200, 440, 230], board(), padding=0)
    padded = region_box_in_source([400, 200, 440, 230], board())
    assert tight[0] - padded[0] >= MIN_PADDING * 0.5


# ------------------------------------------------------- choosing the frame

def write_video(path, frames, fps=10.0):
    import cv2

    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (width, height))
    if not writer.isOpened():
        pytest.skip("no video writer available in this build of OpenCV")
    for frame in frames:
        writer.write(frame)
    writer.release()


def test_the_frame_without_the_obstruction_is_the_one_chosen(tmp_path):
    """The whole idea: the board behind the lecturer was visible, just not in
    the frame preprocessing happened to pick."""
    import cv2

    clean = np.full((720, 1280, 3), 230, np.uint8)
    cv2.rectangle(clean, (420, 220), (840, 480), (20, 20, 20), 4)
    cv2.line(clean, (420, 350), (840, 350), (20, 20, 20), 3)

    blocked = clean.copy()
    cv2.rectangle(blocked, (430, 230), (830, 470), (0, 0, 0), -1)

    # The obstruction is in a minority of the frames sampled, which is the
    # stated precondition for the no-model fallback. Where it is not - and
    # on these lectures it is not, the lecturer being in shot continuously -
    # the segmenter does this job instead; see `_person_coverage`.
    frames = [blocked] * 20 + [clean] * 80 + [blocked] * 20
    path = tmp_path / "lecture.mp4"
    write_video(path, frames, fps=12.0)

    crop = clean_crop(path, board(crop_box=(0, 0, 1280, 720),
                                  final_shape=(720, 1280),
                                  timestamp=5.0, state_start=0.0),
                      [400, 200, 860, 500], span=4.0, count=9)
    assert crop is not None
    # The obstruction is solid black; a clean view is not.
    assert crop.mean() > 100


def test_the_median_fallback_is_only_as_good_as_its_assumption():
    """Stated so it is not mistaken for a general solution. With the
    obstruction in most frames the median is contaminated and the choice is
    wrong - which is why segmentation leads and this only follows."""
    import numpy as np
    from lecturelens.vision.source_crop import _median_choice

    clean = np.full((40, 40, 3), 220, np.uint8)
    blocked = np.zeros((40, 40, 3), np.uint8)
    assert _median_choice([clean, blocked, blocked, blocked]) != 0
    assert _median_choice([clean, clean, clean, blocked]) == 0


def test_a_missing_video_is_not_an_error(tmp_path):
    assert clean_crop(tmp_path / "nope.mp4", board(), [0, 0, 100, 100]) is None


def test_a_degenerate_box_is_refused(tmp_path):
    assert clean_crop(tmp_path / "nope.mp4", board(), [10, 10, 11, 11]) is None


# ------------------------------------------------------------- the fallback

def test_a_cache_without_the_json_keeps_the_original_crop(tmp_path):
    """A slightly worse picture beats a missing one, and the caller cannot
    tell the difference."""
    source = FigureSource(tmp_path)
    assert source.display_path("regions/board_001_r00.png") == (
        "regions/board_001_r00.png")


def test_a_path_that_is_not_a_region_is_left_alone(tmp_path):
    assert FigureSource(tmp_path)._identify("something.png") is None
    assert FigureSource(tmp_path)._identify("board_008_r01.png") == (8, 1)


# -------------------------------------------------------- the content gate

def write_image(path, array):
    import cv2
    cv2.imwrite(str(path), array)
    return str(path)


def test_a_flat_patch_is_not_a_figure(tmp_path):
    """What is left where a person was erased: smooth, and nothing drawn."""
    flat = np.full((300, 400, 3), 200, np.uint8)
    assert not carries_content(write_image(tmp_path / "flat.png", flat))


def test_a_sliver_is_not_a_figure(tmp_path):
    """`21x216` and `18x211` were published; both are a slide's edge."""
    import cv2
    sliver = np.full((216, 21, 3), 200, np.uint8)
    cv2.line(sliver, (0, 0), (21, 216), (0, 0, 0), 3)
    assert not carries_content(write_image(tmp_path / "sliver.png", sliver))


def test_a_crop_too_small_to_read_is_not_a_figure(tmp_path):
    import cv2
    small = np.full((40, 60, 3), 200, np.uint8)
    cv2.circle(small, (30, 20), 12, (0, 0, 0), 2)
    assert not carries_content(write_image(tmp_path / "small.png", small))


def test_a_drawn_diagram_is_a_figure(tmp_path):
    import cv2
    figure = np.full((300, 400, 3), 240, np.uint8)
    cv2.circle(figure, (200, 150), 90, (0, 0, 0), 2)
    cv2.line(figure, (20, 150), (380, 150), (0, 0, 0), 2)
    for x in range(40, 380, 30):
        cv2.line(figure, (x, 60), (x, 240), (60, 60, 60), 1)
    assert carries_content(write_image(tmp_path / "figure.png", figure))


def test_an_unreadable_file_counts_as_content(tmp_path):
    """The gate drops blanks. It must not become another way for a figure to
    vanish because a codec was missing."""
    broken = tmp_path / "broken.png"
    broken.write_bytes(b"not an image")
    assert carries_content(str(broken))


def test_the_thresholds_sit_in_the_measured_gap():
    """Measured on the published figures: the two blanks scored 0.000 and
    0.003 edge density, and the lowest genuine figure scored 0.012."""
    from lecturelens.vision.figures import MIN_EDGE_DENSITY
    assert 0.003 < MIN_EDGE_DENSITY < 0.012
    assert MIN_SIDE >= 80
    assert MAX_ASPECT >= 5


def test_the_search_stops_at_the_end_of_the_board_state():
    """Sampling past a state's end returns a frame of the next slide, which
    would be published under this slide's caption with nothing in the
    document to show it had happened."""
    from lecturelens.vision.source_crop import _candidate_times

    state = board(timestamp=100.0, state_start=98.0)
    state["state_end"] = 104.0
    times = _candidate_times(state, span=8.0, count=9, duration=600.0)
    assert min(times) >= 98.0
    assert max(times) <= 104.0


def test_without_a_known_end_the_span_is_the_only_guard():
    times = _candidate_times_unbounded()
    assert max(times) <= 108.0


def _candidate_times_unbounded():
    from lecturelens.vision.source_crop import _candidate_times
    return _candidate_times(board(timestamp=100.0, state_start=98.0),
                            span=8.0, count=9, duration=600.0)


# ------------------------------------ a figure that is not a figure at all

def test_the_person_threshold_sits_in_the_measured_gap():
    """Measured over all 50 published figures, the two populations do not
    overlap: 48 real figures run 0.000 to 0.172, and the two photographs of
    the lecturer sit at 0.437 and 0.444. The first attempt used 0.45 and
    caught neither."""
    from lecturelens.vision.source_crop import MAX_PERSON_SHARE
    assert 0.18 < MAX_PERSON_SHARE < 0.43


def test_content_similarity_ignores_where_a_person_was(tmp_path):
    """The frames worth having are precisely the ones that differ where
    somebody was standing, so comparing them directly would reject them."""
    import numpy as np

    from lecturelens.vision.source_crop import _content_similarity

    board = np.full((120, 200, 3), 230, np.uint8)
    board[40:80, 20:180] = 30                  # the writing
    occluded = board.copy()
    occluded[:, 150:] = 0                      # somebody standing on the right

    mask = np.zeros((120, 200), bool)
    mask[:, 150:] = True

    assert _content_similarity(board, occluded, mask) > 0.9
    assert _content_similarity(board, occluded, None) < 0.9


def test_a_different_slide_is_not_a_cleaner_frame():
    """A board state can outlast the slide inside it. One economics board
    returned a frame from before the slide animated in - an empty
    blackboard where the bundle promised the slide."""
    import numpy as np

    from lecturelens.vision.source_crop import (
        MIN_CONTENT_SIMILARITY,
        _content_similarity,
    )

    slide = np.full((120, 200, 3), 230, np.uint8)
    slide[30:90, 20:180] = 20
    blank = np.full((120, 200, 3), 15, np.uint8)
    assert _content_similarity(slide, blank, None) < MIN_CONTENT_SIMILARITY


def test_a_fully_masked_comparison_is_not_a_mismatch():
    """A region that is almost all person is for the person gate to decide,
    not this one."""
    import numpy as np

    from lecturelens.vision.source_crop import _content_similarity

    a = np.full((60, 60, 3), 200, np.uint8)
    b = np.zeros((60, 60, 3), np.uint8)
    assert _content_similarity(a, b, np.ones((60, 60), bool)) == 1.0


# ------------------------------------------- is this even the same board?

def test_ink_density_sees_text_that_ssim_cannot():
    """A projected slide on a dark board covers few pixels, so its presence
    barely moves a structural comparison - every candidate on one economics
    board scored 0.77-0.82 against the keyframe, blank board and slide
    alike. Edges see the text, because the text is what the edges are."""
    import cv2
    import numpy as np

    from lecturelens.vision.source_crop import _content_similarity, _ink_density

    blank = np.full((400, 700, 3), 20, np.uint8)
    slide = blank.copy()
    for y in range(80, 200, 18):
        cv2.putText(slide, "The process of rapid integration", (60, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 240, 240), 1)

    assert _content_similarity(slide, blank, None) > 0.5   # SSIM shrugs
    assert _ink_density(slide) > _ink_density(blank) * 3   # ink does not


def test_the_ink_band_matches_the_measured_frames():
    """Measured on the economics board: the frame showing the same slide
    scores 0.86 of the keyframe, the blank board afterwards 0.35 to 0.47,
    and a different slide 2.71."""
    from lecturelens.vision.source_crop import INK_BAND
    low, high = INK_BAND
    assert low <= 0.86 <= high          # the same slide is kept
    assert 0.47 < low                   # the blank board is dropped
    assert high < 2.71                  # a different slide is dropped


def test_more_ink_than_the_keyframe_is_welcome():
    """A frame where the lecturer has stepped aside reveals text the
    keyframe had hidden, which is the whole point of the search."""
    from lecturelens.vision.source_crop import INK_BAND
    assert INK_BAND[1] > 1.0


def test_an_empty_crop_has_no_ink():
    import numpy as np

    from lecturelens.vision.source_crop import _ink_density
    assert _ink_density(None) == 0.0
    assert _ink_density(np.zeros((0, 0, 3), np.uint8)) == 0.0
