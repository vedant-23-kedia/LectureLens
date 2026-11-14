"""Tests for the maximum-gap guarantee on keyframe selection.

Change detection alone leaves the board unobserved for minutes: across the
three reference lectures the longest gaps were 174s, 250s and 300s. Everything
downstream is anchored to a board being on screen, so those holes are where
cross-modal resolution fails - twelve of fourteen deictic mentions in the
sparsest lecture had no candidate region at all.

The guarantee is simple and the tests hold it to the letter: no two keyframes
further apart than the limit, ends included.
"""

from __future__ import annotations

import pytest

from lecturelens.vision.keyframes import _fill_long_gaps


def samples(duration: float = 320.0, interval: float = 2.0):
    count = int(duration / interval)
    return [i * interval for i in range(count)], [0.01] * count


def gaps(moments):
    return [b[0] - a[0] for a, b in zip(moments, moments[1:])]


def test_a_long_gap_is_filled():
    timestamps, scores = samples()
    out = _fill_long_gaps([(10.0, 0.6), (300.0, 0.7)], timestamps, scores, 60.0, 2.0)
    assert len(out) > 2
    assert max(gaps(out)) <= 60.0


def test_detected_changes_are_preserved_exactly():
    """Filling adds frames; it never moves or drops a detected change."""
    timestamps, scores = samples()
    original = [(10.0, 0.6), (50.0, 0.7), (90.0, 0.5)]
    out = _fill_long_gaps(original, timestamps, scores, 60.0, 2.0)
    detected = [(m, s) for m, s, reason in out if reason == "board_change"]
    assert detected == original


def test_nothing_is_inserted_between_closely_spaced_changes():
    timestamps, scores = samples(duration=100.0)
    original = [(10.0, 0.6), (50.0, 0.7), (90.0, 0.5)]
    out = _fill_long_gaps(original, timestamps, scores, 60.0, 2.0)
    between = [row for row in out if 10.0 < row[0] < 90.0 and row[2] == "gap_fill"]
    assert between == []


def test_the_opening_stretch_is_covered():
    """A lecture that starts with three minutes of writing before any wipe."""
    timestamps, scores = samples()
    out = _fill_long_gaps([(300.0, 0.7)], timestamps, scores, 60.0, 2.0)
    assert out[0][0] <= 60.0


def test_the_closing_stretch_is_covered():
    timestamps, scores = samples()
    out = _fill_long_gaps([(10.0, 0.6)], timestamps, scores, 60.0, 2.0)
    assert timestamps[-1] - out[-1][0] <= 60.0


def test_filled_frames_are_labelled_so_they_can_be_told_apart():
    timestamps, scores = samples()
    out = _fill_long_gaps([(10.0, 0.6), (300.0, 0.7)], timestamps, scores, 60.0, 2.0)
    reasons = {row[2] for row in out}
    assert reasons == {"board_change", "gap_fill"}
    assert sum(1 for row in out if row[2] == "board_change") == 2


def test_results_are_in_time_order():
    timestamps, scores = samples()
    out = _fill_long_gaps([(300.0, 0.7), (10.0, 0.6)], timestamps, scores, 60.0, 2.0)
    assert [row[0] for row in out] == sorted(row[0] for row in out)


def test_snapping_never_breaks_the_guarantee():
    """The first implementation snapped to the strongest nearby change.

    That bunched filled frames towards whatever movement there was and left a
    90s hole behind, defeating the one promise this function makes. Snapping
    goes no further than the nearest sampled instant.
    """
    timestamps, scores = samples()
    scores[40] = 0.95                      # a strong change at 80s
    out = _fill_long_gaps([(10.0, 0.6), (300.0, 0.7)], timestamps, scores, 60.0, 2.0)
    assert max(gaps(out)) <= 60.0


def test_a_zero_limit_disables_filling():
    timestamps, scores = samples()
    out = _fill_long_gaps([(10.0, 0.6)], timestamps, scores, 0.0, 2.0)
    assert out == [(10.0, 0.6, "board_change")]


def test_no_samples_is_handled():
    assert _fill_long_gaps([(10.0, 0.6)], [], [], 60.0, 2.0) == [
        (10.0, 0.6, "board_change")
    ]


def test_no_detected_changes_still_covers_the_lecture():
    """A board nobody ever wipes must still be sampled."""
    timestamps, scores = samples()
    out = _fill_long_gaps([], timestamps, scores, 60.0, 2.0)
    assert out
    assert max(gaps(out)) <= 60.0
    assert all(row[2] == "gap_fill" for row in out)


@pytest.mark.parametrize("limit", [30.0, 60.0, 120.0])
def test_the_guarantee_holds_at_any_limit(limit):
    timestamps, scores = samples(duration=900.0)
    out = _fill_long_gaps([(10.0, 0.6), (800.0, 0.7)], timestamps, scores, limit, 2.0)
    assert max(gaps(out)) <= limit


def test_moments_are_never_negative():
    timestamps, scores = samples()
    out = _fill_long_gaps([(1.0, 0.6), (300.0, 0.7)], timestamps, scores, 60.0, 2.0)
    assert all(row[0] >= 0.0 for row in out)
