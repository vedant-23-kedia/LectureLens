"""Tests for collapsing a board's regions back into one frame-level reading.

The roll-up is what the OCR evaluation and the fusion layer consume, and its
text projection decides what counts as "the board's text". Getting that wrong
loses real text without any stage failing: measured on the reference deck,
excluding diagram labels left nine of thirteen boards returning under 80% of
their transcribed length and one returning nothing at all.
"""

from __future__ import annotations

from lecturelens.stages.ocr import _frame_reading


def region(order, label, content, confidence=0.9, area=0.2, meta=None):
    return {
        "order": order, "used_label": label, "content": content,
        "confidence": confidence, "area_fraction": area, "meta": meta or {},
    }


ROUTE = {"label": "printed", "timestamp": 42.0}


def test_text_regions_are_joined_in_reading_order():
    frame = _frame_reading([
        region(1, "printed", "second line"),
        region(0, "printed", "first line"),
    ], ROUTE)
    assert frame["text_content"] == "first line\nsecond line"


def test_diagram_labels_count_as_board_text():
    """Axis names and callouts are text on the board, and OCR already read them.

    The diagram expert runs the printed-text engine over its crop, so the
    labels exist; excluding them from the text projection discarded them.
    """
    frame = _frame_reading([
        region(0, "printed", "Image Formed by multiple Mirrors"),
        region(1, "diagram", {"image": "x.png"},
               meta={"label_text": "Mirror 1, Mirror 2, Object"}),
    ], ROUTE)
    assert "Mirror 1, Mirror 2, Object" in frame["text_content"]


def test_a_diagram_without_labels_adds_nothing():
    frame = _frame_reading([
        region(0, "printed", "heading"),
        region(1, "diagram", {"image": "x.png"}, meta={"label_text": ""}),
    ], ROUTE)
    assert frame["text_content"] == "heading"


def test_equations_stay_out_of_the_text_projection():
    """Scoring LaTeX against prose ground truth is pure insertion error."""
    frame = _frame_reading([
        region(0, "printed", "Lens Maker's formula"),
        region(1, "equation", r"\frac{1}{f}"),
    ], ROUTE)
    assert r"\frac" not in frame["text_content"]
    assert r"\frac" in frame["content"], "the full roll-up still keeps it"


def test_the_full_roll_up_keeps_everything():
    frame = _frame_reading([
        region(0, "printed", "heading"),
        region(1, "equation", "E = mc^2"),
    ], ROUTE)
    assert "heading" in frame["content"] and "E = mc^2" in frame["content"]


def test_confidence_is_area_weighted():
    """A confident caption should not outweigh a shaky main derivation."""
    frame = _frame_reading([
        region(0, "printed", "tiny", confidence=1.0, area=0.02),
        region(1, "printed", "main", confidence=0.2, area=0.60),
    ], ROUTE)
    assert frame["confidence"] < 0.5


def test_an_empty_board_yields_empty_text():
    frame = _frame_reading([], ROUTE)
    assert frame["text_content"] == ""
    assert frame["content"] == ""


def test_blank_regions_are_skipped():
    frame = _frame_reading([
        region(0, "printed", "   "),
        region(1, "printed", "real text"),
    ], ROUTE)
    assert frame["text_content"] == "real text"


def test_the_frame_label_is_the_area_weighted_majority():
    frame = _frame_reading([
        region(0, "printed", "a", area=0.05),
        region(1, "diagram", {"image": "x.png"}, area=0.60),
    ], ROUTE)
    assert frame["used_label"] == "diagram"
