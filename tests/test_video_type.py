"""Tests for recognising what kind of lecture video this is.

The thresholds come from five real lectures, and the numbers in these tests
are theirs. The point of fixing them here is that if someone retunes the
boundaries, the consequence - a slide deck read as animation, and its boards
thinned out - shows up as a failure rather than as quietly worse notes.
"""

from __future__ import annotations

import pytest

from lecturelens.vision.video_type import (
    SETTINGS,
    classify,
    settings_for,
)


def scores_for(samples, peaks, mean, top):
    """A distribution with the shape a real lecture's scores had.

    Faithful in the two things the classifier reads - how many samples clear
    the threshold, and how high the highest goes - and *not* in the mean,
    which this inflates by replacing every peak with the maximum. Do not
    assert on `mean_change` from these fixtures.
    """
    return [mean] * (samples - peaks) + [top] * peaks


# ---------------------------------------------------- the five real lectures

def test_a_slide_deck_is_recognised():
    """Physics, 15 minutes: 19 sharp changes, peaks at 0.76."""
    got = classify(scores_for(449, 19, 0.209, 0.761), 898.3, 0.402)
    assert got.name == "slides"


def test_a_second_slide_deck_is_recognised():
    """History, 18.5 minutes, a faster deck at 1.6 changes a minute."""
    got = classify(scores_for(556, 29, 0.128, 0.930), 1112.4, 0.586)
    assert got.name == "slides"


def test_a_whiteboard_is_recognised():
    """Writing accumulates and nothing is ever wiped, so the sharpest change
    in the whole lecture is 0.19 where every deck here exceeds 0.74."""
    got = classify(scores_for(357, 7, 0.080, 0.194), 715.2, 0.148)
    assert got.name == "board"
    assert got.confidence > 0.7


def test_an_animated_explainer_is_recognised():
    """35 minutes, 105 sharp changes - 3.0 a minute against 1.3-1.6 for a
    deck. Note the mean is the *lowest* of any lecture here: animation holds
    a near-static frame and cuts, rather than moving continuously."""
    got = classify(scores_for(1056, 105, 0.074, 0.942), 2111.7, 0.502)
    assert got.name == "animated"
    assert got.peaks_per_minute > 2.5


def test_two_videos_with_the_same_average_change_can_differ():
    """The measurement that overturned the obvious assumption, as a property
    of the rule rather than of one lecture: the real animated explainer has
    the *lowest* mean change of all five and is nothing like the whiteboard
    that shares it. So the decision must not rest on the average.

    Both distributions below average 0.1; only the peaks differ.
    """
    calm = [0.1] * 1000
    spiky = [0.05] * 950 + [1.05] * 50        # same mean, sharp changes
    assert abs(sum(calm) / 1000 - sum(spiky) / 1000) < 0.01

    board = classify(calm, 1200.0, 0.5)
    animated = classify(spiky, 1200.0, 0.5)
    assert board.name == "board"              # nothing ever changes sharply
    assert animated.name == "animated"        # 2.5 sharp changes a minute


# --------------------------------------------------------- being careful

def test_a_video_between_the_classes_is_left_alone():
    """Five lectures place the boundary roughly. Guessing in the gap would
    change how a lecture is read on the strength of an unvalidated number."""
    got = classify(scores_for(600, 44, 0.15, 0.8), 1200.0, 0.5)
    assert got.name == "unknown"
    assert settings_for(got) == {}


def test_a_low_confidence_guess_changes_nothing():
    """A confident wrong answer costs content: thinning a deck's boards
    because it looked animated loses the slides in between, and nothing
    downstream can recover them."""
    from lecturelens.vision.video_type import VideoType

    unsure = VideoType("animated", 0.3, "borderline", 2.4, 0.9, 0.1)
    assert settings_for(unsure) == {}


def test_too_few_samples_is_not_a_guess():
    assert classify([0.1, 0.2], 60.0, 0.3).name == "unknown"


def test_no_samples_at_all():
    assert classify([], 0.0, 0.3).name == "unknown"


# ------------------------------------------------------------ the settings

def test_no_type_changes_the_keyframe_gaps():
    """Measured, widening the gap loses content for every type.

    On the animated lecture a 25s gap dropped 98 boards to 47 and lost 47
    words the transcript never says - GATT, Marshall, opium, Sub-Saharan. On
    the economics slide deck a 15s gap lost 36. The one type it cost nothing,
    the whiteboard, has changes further apart than any gap tried, so it is
    untested rather than safe. Every type therefore keeps the defaults, and
    this test is what stops the idea being re-added without a measurement
    behind it: see scripts/keyframe_gap_experiment.py.
    """
    cases = [
        ("animated",  scores_for(1056, 105, 0.074, 0.942), 2111.7, 0.502),
        ("board",     scores_for(357, 7, 0.080, 0.194), 715.2, 0.148),
        ("slides",    scores_for(449, 19, 0.209, 0.761), 898.3, 0.402),
    ]
    for expected, scores, duration, threshold in cases:
        got = classify(scores, duration, threshold)
        assert got.name == expected, f"{expected} classified as {got.name}"
        assert settings_for(got) == {}, f"{expected} would change the gaps"


def test_a_close_call_is_refused_before_it_reaches_the_gaps():
    """The guard is why SETTINGS can be empty rather than cautious: anything
    added later has to clear the confidence bar first."""
    uncertain = classify(scores_for(449, 19, 0.209, 0.761), 898.3, 0.402)
    assert settings_for(uncertain, minimum_confidence=0.99) == {}


def test_slide_decks_keep_the_defaults():
    """The defaults were tuned on slide decks; changing them for the case
    they were built for would be a regression dressed as a feature."""
    got = classify(scores_for(449, 19, 0.209, 0.761), 898.3, 0.402)
    assert settings_for(got) == {}


def test_every_named_type_has_settings():
    for name in ("slides", "board", "animated", "unknown"):
        assert name in SETTINGS


def test_the_reason_is_human_readable():
    """It lands in the cached stats, where a surprising board count has to be
    explainable without rerunning anything."""
    got = classify(scores_for(1056, 105, 0.074, 0.942), 2111.7, 0.502)
    assert "a minute" in got.reason
    assert "type" in got.to_dict()
