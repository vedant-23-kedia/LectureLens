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


# ------------------------------------------------------- output verification

def _out(content, confidence):
    class _O:
        def __init__(self):
            self.content = content
            self.confidence = confidence
    return _O()


def test_an_empty_read_triggers_a_retry():
    """A failed read is not a blank board, and downstream cannot tell."""
    from lecturelens.stages.ocr import _needs_retry

    assert _needs_retry([("equation", _out("", 0.9))], 0.6)


def test_confident_looking_garbage_triggers_a_retry():
    """The failure no routing check can catch.

    A 21%-of-board text block was routed to the equation expert, came back as
    fluent LaTeX at 0.48 and was dropped from the text projection, taking that
    board from 2.6% to 39.2% CER. The text expert read the same crop at 0.99.
    """
    from lecturelens.stages.ocr import _needs_retry

    assert _needs_retry([("equation", _out(r"\begin{array}{l}{{\left|", 0.48))], 0.6)


def test_a_genuine_equation_is_not_retried():
    """pix2tex scores a real formula ~0.95, well clear of the floor."""
    from lecturelens.stages.ocr import _needs_retry

    assert not _needs_retry([("equation", _out(r"\frac{1}{f}", 0.95))], 0.6)


def test_a_confident_text_read_is_not_retried():
    from lecturelens.stages.ocr import _needs_retry

    assert not _needs_retry([("printed", _out("Focal Length (f)", 0.99))], 0.6)


def test_a_successful_retry_stops_the_search():
    from lecturelens.stages.ocr import _needs_retry

    outputs = [("equation", _out("x", 0.48)), ("printed", _out("Focal Length", 0.99))]
    assert not _needs_retry(outputs, 0.6)


def test_a_diagram_dict_counts_as_content():
    from lecturelens.stages.ocr import _has_content

    assert _has_content([("diagram", _out({"image": "x.png"}, 0.5))])


# --------------------------------------------------- oversized equations

def test_an_oversized_region_is_too_big_to_be_one_equation():
    """pix2tex reads a single equation and has no detector.

    Handing it a region covering most of the board costs minutes and returns
    the collapsed output latex_plausibility already penalises: on the
    handwriting lecture one board of seven such regions ran 26 minutes against
    77 seconds for a normal one, and 19 of its 32 equation regions covered more
    than a quarter of the board, some as much as 76%.
    """
    from lecturelens.config import load_config

    threshold = load_config().get("ocr.equation.max_area_fraction")
    assert 0.0 < threshold < 1.0
    assert 0.76 > threshold, "the observed pathological regions must be caught"
    assert 0.05 < threshold, "a normal equation crop must not be"


def test_the_oversize_expert_segments_internally():
    """The replacement has to be a reader that can find its own lines.

    Rerouting to another detector-less expert would change which model is slow
    rather than fix anything.
    """
    from lecturelens.config import load_config

    assert load_config().get("ocr.equation.oversize_expert") in ("printed", "handwriting")
