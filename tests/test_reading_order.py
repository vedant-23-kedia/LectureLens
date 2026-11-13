"""Tests for putting OCR detections back into reading order.

PaddleOCR returns detections in its own order, not top-to-bottom. Joining them
as they arrive scrambles multi-line text while every individual word stays
correct, so nothing looks broken: on the reference deck a two-line bullet came
back as "size as the object. / The image is same" and scored 48.6% CER purely
from ordering. These tests pin the ordering because that failure is invisible
by eye.
"""

from __future__ import annotations

from lecturelens.experts.ocr_printed import reading_order


def line(text: str, x0: int, y0: int, x1: int, y1: int, confidence: float = 0.9) -> dict:
    return {
        "text": text, "confidence": confidence,
        "box": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
    }


def texts(lines) -> list[str]:
    return [item["text"] for item in reading_order(lines)]


def test_lines_are_ordered_top_to_bottom():
    scrambled = [
        line("third", 100, 200, 400, 240),
        line("first", 100, 0, 400, 40),
        line("second", 100, 100, 400, 140),
    ]
    assert texts(scrambled) == ["first", "second", "third"]


def test_the_exact_regression_from_the_reference_deck():
    scrambled = [
        line("size as the object.", 304, 120, 700, 160),
        line("The image is same", 304, 53, 700, 95),
    ]
    assert texts(scrambled) == ["The image is same", "size as the object."]


def test_side_by_side_lines_go_left_to_right():
    """Two columns inside one region must not interleave."""
    rows = [
        line("right", 900, 60, 1100, 100),
        line("left", 100, 62, 300, 102),
    ]
    assert texts(rows) == ["left", "right"]


def test_rows_are_grouped_before_being_ordered_by_x():
    lines = [
        line("b", 900, 58, 1100, 98),
        line("a", 100, 62, 300, 102),
        line("c", 100, 200, 300, 240),
    ]
    assert texts(lines) == ["a", "b", "c"]


def test_a_slightly_skewed_line_still_counts_as_one_row():
    """A projected slide is never perfectly level."""
    lines = [
        line("right", 900, 66, 1100, 104),
        line("left", 100, 60, 300, 98),
    ]
    assert texts(lines) == ["left", "right"]


def test_a_genuinely_lower_line_is_not_merged_into_the_row():
    lines = [
        line("below", 900, 300, 1100, 340),
        line("above", 100, 60, 300, 100),
    ]
    assert texts(lines) == ["above", "below"]


def test_detections_without_a_box_are_kept():
    """Dropping them would lose text to a sorting concern."""
    lines = [
        line("second", 100, 100, 400, 140),
        {"text": "no box", "confidence": 0.9},
        line("first", 100, 0, 400, 40),
    ]
    assert texts(lines) == ["first", "second", "no box"]


def test_a_single_line_is_returned_unchanged():
    one = [line("only", 0, 0, 10, 10)]
    assert reading_order(one) == one


def test_an_empty_list_is_handled():
    assert reading_order([]) == []


def test_transposed_boxes_are_repaired(tmp_path):
    """PaddleOCR can return boxes in a rotated frame, with x and y swapped.

    Its document-orientation stage is built for scanned pages; on a small wide
    slide crop it decides the page is rotated, recognises the text correctly
    and reports the geometry rotated. A 475x124 crop came back with boxes of
    70x462, which made reading order meaningless. The test is geometric: a
    detection cannot be taller than the image it was found in.
    """
    import cv2
    import numpy as np

    from lecturelens.experts.ocr_printed import _repair_transposed_boxes

    path = tmp_path / "crop.png"
    cv2.imwrite(str(path), np.full((124, 475, 3), 255, np.uint8))

    repaired = _repair_transposed_boxes(
        [{"text": "a", "box": [[3, 0], [73, 0], [73, 462], [3, 462]]}], path
    )
    box = repaired[0]["box"]
    assert max(p[1] for p in box) <= 124, "must fit inside the crop's height"
    assert max(p[0] for p in box) > 400, "and span most of its width"


def test_correct_boxes_are_left_alone(tmp_path):
    import cv2
    import numpy as np

    from lecturelens.experts.ocr_printed import _repair_transposed_boxes

    path = tmp_path / "crop.png"
    cv2.imwrite(str(path), np.full((124, 475, 3), 255, np.uint8))

    original = [[0, 0], [462, 0], [462, 62], [0, 62]]
    repaired = _repair_transposed_boxes(
        [{"text": "a", "box": [list(p) for p in original]}], path
    )
    assert repaired[0]["box"] == original


def test_repair_is_a_no_op_without_boxes(tmp_path):
    from lecturelens.experts.ocr_printed import _repair_transposed_boxes

    lines = [{"text": "a", "confidence": 0.9}]
    assert _repair_transposed_boxes(lines, tmp_path / "absent.png") == lines


def test_nothing_is_added_or_lost():
    lines = [
        line("c", 100, 200, 300, 240),
        line("a", 100, 0, 300, 40),
        {"text": "x", "confidence": 0.5},
        line("b", 100, 100, 300, 140),
    ]
    assert sorted(texts(lines)) == ["a", "b", "c", "x"]
