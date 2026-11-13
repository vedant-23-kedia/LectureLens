"""Tests for board region segmentation.

The images here are synthetic on purpose: a test that asserts "17 regions" on a
real lecture frame breaks the moment a threshold moves and tells you nothing
about why. These build boards whose correct answer is known by construction -
two columns, three lines, a rule in the middle - so a failure names the
behaviour that broke.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from lecturelens.vision.regions import (
    Region,
    count_lines,
    find_columns,
    find_regions,
    ink_mask,
    remove_rules,
    rule_cuts,
)


def blank(height: int = 400, width: int = 800) -> np.ndarray:
    """A white board with nothing on it."""
    return np.full((height, width, 3), 245, np.uint8)


def write(board: np.ndarray, text: str, origin: tuple[int, int], scale: float = 1.0):
    cv2.putText(board, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (20, 20, 20), 2)
    return board


# ------------------------------------------------------------------- ink mask

def test_ink_mask_marks_writing_not_surface():
    board = write(blank(), "hello", (40, 100), 2.0)
    mask = ink_mask(board)
    assert mask.dtype == np.uint8
    # Ink is the minority class on a board with a few words on it.
    assert 0 < (mask > 0).mean() < 0.3


def test_ink_mask_handles_dark_boards():
    """A blackboard is a board too: ink must still come back as the minority."""
    board = np.full((400, 800, 3), 20, np.uint8)
    cv2.putText(board, "chalk", (40, 200), cv2.FONT_HERSHEY_SIMPLEX, 2.0,
                (235, 235, 235), 3)
    mask = ink_mask(board)
    assert 0 < (mask > 0).mean() < 0.3


def test_empty_board_has_no_regions():
    assert find_regions(blank()) == []


# ----------------------------------------------------------------------- rules

def test_rule_cuts_finds_a_drawn_divider():
    board = blank()
    cv2.line(board, (400, 20), (400, 380), (20, 20, 20), 3)
    cuts = rule_cuts(ink_mask(board))
    assert cuts, "a full-height line is a column divider"
    assert any(abs(cut - 400) <= 6 for cut in cuts)


def test_rule_cuts_tolerates_a_wobbly_hand_drawn_line():
    """The reason find_rules smears before opening.

    A line drawn by hand drifts a few pixels across its length. A strictly
    1-pixel-wide kernel misses it entirely, which on the reference handwriting
    lecture meant the two columns were never separated.
    """
    board = blank()
    points = [(400 + int(4 * np.sin(y / 50)), y) for y in range(20, 380)]
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        cv2.line(board, (x0, y0), (x1, y1), (20, 20, 20), 3)
    cuts = rule_cuts(ink_mask(board))
    assert any(abs(cut - 400) <= 10 for cut in cuts)


def test_remove_rules_keeps_the_writing():
    board = write(blank(), "text", (60, 200), 1.5)
    with_rule = board.copy()
    cv2.line(with_rule, (400, 20), (400, 380), (20, 20, 20), 3)

    before = (remove_rules(ink_mask(board)) > 0).sum()
    after = (remove_rules(ink_mask(with_rule)) > 0).sum()
    # The rule is gone, so adding it changed almost nothing.
    assert abs(int(after) - int(before)) < 0.25 * before


def test_short_strokes_are_not_rules():
    board = blank()
    cv2.line(board, (400, 180), (400, 220), (20, 20, 20), 3)   # 40px, not a rule
    assert not rule_cuts(ink_mask(board))


# --------------------------------------------------------------------- columns

def test_find_columns_splits_at_a_whitespace_gutter():
    board = blank()
    write(board, "left", (40, 120), 1.5)
    write(board, "right", (520, 120), 1.5)
    columns = find_columns(ink_mask(board))
    assert len(columns) == 2
    assert columns[0][1] <= columns[1][0]


def test_find_columns_is_one_column_without_a_gutter():
    board = write(blank(), "one continuous line of writing here", (20, 200), 1.0)
    assert len(find_columns(ink_mask(board))) == 1


def test_narrow_strips_merge_instead_of_being_dropped():
    """A board's frame edge reads as a rule; its content must not be discarded."""
    board = blank()
    write(board, "body text", (40, 200), 1.5)
    write(board, "x", (770, 200), 0.8)          # content in the last few pixels
    columns = find_columns(ink_mask(board), extra_cuts=[780])
    assert columns[-1][1] == 800, "the final strip must still reach the edge"
    assert all(c[1] - c[0] >= 64 for c in columns), "no sliver columns"


# ---------------------------------------------------------------------- blocks

def test_regions_separate_two_columns():
    board = blank(500, 1000)
    for i, y in enumerate((100, 180, 260)):
        write(board, f"left line {i}", (40, y), 1.0)
        write(board, f"right line {i}", (560, y), 1.0)

    regions = find_regions(board)
    assert len(regions) >= 2
    assert len({r.column for r in regions}) == 2, "two columns must stay apart"
    # No region may straddle the gutter.
    for region in regions:
        assert not (region.box[0] < 450 and region.box[2] > 550)


def test_regions_do_not_snowball_into_one_block():
    """The merge bug this module was fixed for.

    Scaling the merge tolerance to the taller box made every merge widen its own
    tolerance, so a board collapsed into a single region covering ~96% of the
    frame. The tolerance is measured against typical line height instead, so two
    groups separated by a wide blank band stay separate.
    """
    board = blank(800, 800)
    write(board, "top block", (40, 60), 1.0)
    write(board, "top block two", (40, 110), 1.0)
    write(board, "bottom block", (40, 700), 1.0)

    regions = find_regions(board)
    assert len(regions) >= 2
    assert max(r.area_fraction for r in regions) < 0.6


def test_regions_are_in_reading_order():
    board = blank(500, 1000)
    write(board, "A", (40, 100), 1.5)
    write(board, "B", (40, 300), 1.5)
    write(board, "C", (600, 100), 1.5)

    regions = find_regions(board)
    orders = [r.order for r in regions]
    assert orders == sorted(orders) == list(range(len(regions)))
    # Columns first, then top-to-bottom inside a column.
    keys = [(r.column, r.box[1]) for r in regions]
    assert keys == sorted(keys)


def test_max_regions_keeps_the_largest():
    board = blank(600, 900)
    for row in range(6):
        for column in range(6):
            write(board, "x", (40 + column * 140, 80 + row * 90), 0.8)
    write(board, "BIG HEADING HERE", (40, 580), 2.0)

    regions = find_regions(board, max_regions=4)
    assert len(regions) <= 4
    assert regions, "the cap must not empty the list"


def test_a_rule_keeps_touching_columns_apart():
    """On a dense board the columns touch; only the drawn rule separates them.

    The longest line of a derivation can reach the formula table beside it, so
    by geometry alone the two are one line and merge. The line the lecturer
    drew between them is the only evidence otherwise.
    """
    board = blank(600, 1200)
    cv2.line(board, (600, 40), (600, 560), (20, 20, 20), 3)
    for y in (120, 200, 280):
        write(board, "left side text", (40, y), 1.0)
        write(board, "right side", (620, y), 1.0)

    regions = find_regions(board)
    for region in regions:
        assert not (region.box[0] < 560 and region.box[2] > 640), \
            "no region may span the drawn rule"


def test_a_rule_does_not_split_what_lies_below_it():
    """A divider usually covers only part of the height.

    Treating it as a full-height cut sliced the formula underneath it in half
    and left a 30px sliver of its own; the repair pass rejoins those pieces.
    """
    board = blank(600, 1200)
    cv2.line(board, (600, 40), (600, 300), (20, 20, 20), 3)   # top half only
    write(board, "a formula running across the cut", (430, 480), 1.0)

    regions = find_regions(board)
    crossing = [r for r in regions if r.box[0] < 600 < r.box[2]]
    assert crossing, "content below the rule must not stay split"


def test_a_wide_strip_does_not_bridge_two_blocks():
    """The marker tray is one wide strip level with everything above it.

    Allowing the repair pass to merge anything side by side let the tray join
    the derivation to the formula table in a single merge, collapsing the
    board. Only slivers may be repaired.
    """
    board = blank(700, 1200)
    cv2.line(board, (600, 40), (600, 560), (20, 20, 20), 3)
    write(board, "left block", (40, 150), 1.2)
    write(board, "right block", (640, 150), 1.2)
    # Pens lying on a tray: separate solid objects spread across the bottom,
    # not one continuous line (which would be removed as a rule).
    for x in range(40, 1150, 150):
        cv2.rectangle(board, (x, 630), (x + 110, 668), (30, 30, 30), -1)

    regions = find_regions(board)
    assert len(regions) >= 3
    for region in regions:
        assert not (region.box[0] < 560 and region.box[2] > 640), \
            "the bottom strip must not bridge the two columns"


def test_rule_spans_report_where_a_rule_reaches():
    from lecturelens.vision.regions import rule_spans

    board = blank(600, 1000)
    cv2.line(board, (500, 100), (500, 400), (20, 20, 20), 3)
    spans = rule_spans(ink_mask(board))
    assert spans
    x, y0, y1 = spans[0]
    assert abs(x - 500) <= 8
    assert y0 <= 120 and y1 >= 380
    assert y1 < 560, "the span must not be reported as full height"


def test_region_crop_matches_its_box():
    board = blank(300, 400)
    region = Region(box=(10, 20, 110, 80), column=0, order=0,
                    ink_fraction=0.1, area_fraction=0.05, lines=1)
    crop = region.crop(board)
    assert crop.shape[:2] == (60, 100)
    assert region.width == 100 and region.height == 60
    assert region.aspect == pytest.approx(100 / 60)


def test_region_round_trips_through_a_dict():
    region = Region(box=(1, 2, 3, 4), column=1, order=2,
                    ink_fraction=0.3, area_fraction=0.4, lines=5)
    assert Region.from_dict(region.to_dict()) == region


def test_to_dict_is_json_friendly():
    import json

    board = blank(400, 700)
    write(board, "something", (40, 200), 1.2)
    for region in find_regions(board):
        json.dumps(region.to_dict())       # must not raise


# ----------------------------------------------------------------- line counts

def test_count_lines_counts_text_lines():
    board = blank(400, 600)
    for i, y in enumerate((80, 160, 240)):
        write(board, f"line {i}", (40, y), 1.0)
    assert count_lines(ink_mask(board)) == 3


def test_count_lines_on_blank_is_zero():
    assert count_lines(ink_mask(blank())) == 0


# ------------------------------------------------------------------ robustness

def test_handles_greyscale_input():
    board = cv2.cvtColor(write(blank(), "grey", (40, 200), 1.5), cv2.COLOR_BGR2GRAY)
    assert find_regions(board)


def test_handles_an_empty_array():
    assert find_regions(np.zeros((0, 0, 3), np.uint8)) == []
    assert find_regions(None) == []
