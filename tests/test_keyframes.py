"""Tests for keyframe extraction.

Scored against a synthetic lecture whose board-change moments are known exactly
(tests/synthetic_video.py), so "did it find the right frames" is a measurement
rather than an opinion.
"""

import numpy as np
import pytest

from lecturelens.vision.keyframes import (
    _local_maxima,
    adaptive_threshold,
    change_score,
    extract_keyframes,
)

pytest.importorskip("cv2")
pytest.importorskip("skimage")


@pytest.fixture(scope="module")
def lecture(tmp_path_factory):
    """A 48s synthetic lecture: 4 board states, wiped at 12s, 24s and 36s."""
    from tests.synthetic_video import make_lecture_video

    directory = tmp_path_factory.mktemp("lecture")
    path, changes = make_lecture_video(
        directory / "lecture.mp4", state_duration=12.0, states=4
    )
    return path, changes, directory


# ------------------------------------------------------------ adaptive cutoff

def test_threshold_tracks_the_distribution_not_a_constant():
    quiet = adaptive_threshold([0.01, 0.02, 0.01, 0.02], sigma=2.0)
    noisy = adaptive_threshold([0.10, 0.20, 0.10, 0.20], sigma=2.0)
    assert noisy > quiet, "a noisier video must demand a bigger drop"


def test_threshold_respects_its_floor():
    """A perfectly static video has std 0; the floor stops everything firing."""
    assert adaptive_threshold([0.0] * 10, floor=0.02) == 0.02


def test_threshold_on_empty_scores():
    assert adaptive_threshold([], floor=0.05) == 0.05


def test_threshold_separates_the_measured_case():
    """Real wipes scored ~0.071 against a ~0.029 background on the synthetic."""
    background = [0.029] * 20
    scores = background + [0.071, 0.071, 0.072]
    threshold = adaptive_threshold(scores, sigma=2.0)
    assert max(background) < threshold < 0.071


# ---------------------------------------------------------------- peak finding

def test_one_change_yields_one_peak_not_a_cluster():
    """A wipe raises the score across neighbouring samples; only the top counts."""
    scores = [0.01, 0.05, 0.09, 0.05, 0.01]
    assert _local_maxima(scores, threshold=0.04) == [2]


def test_separate_changes_yield_separate_peaks():
    scores = [0.01, 0.09, 0.01, 0.01, 0.08, 0.01]
    assert _local_maxima(scores, threshold=0.04) == [1, 4]


def test_nothing_below_threshold_is_a_peak():
    assert _local_maxima([0.01, 0.02, 0.01], threshold=0.5) == []


# ---------------------------------------------------------------- change score

def test_identical_frames_score_zero():
    frame = np.full((80, 120), 128, dtype=np.uint8)
    assert change_score(frame, frame) == pytest.approx(0.0, abs=1e-6)


def test_different_frames_score_higher_than_similar_ones():
    base = np.full((80, 120), 128, dtype=np.uint8)
    slightly = base.copy()
    slightly[10:20, 10:20] = 200
    very = np.zeros((80, 120), dtype=np.uint8)
    assert change_score(base, slightly) < change_score(base, very)


def test_missing_or_mismatched_frames_score_maximally():
    frame = np.full((80, 120), 128, dtype=np.uint8)
    assert change_score(None, frame) == 1.0
    assert change_score(frame, np.full((40, 60), 128, dtype=np.uint8)) == 1.0


# ------------------------------------------------------- end-to-end extraction

def test_every_board_change_is_found(lecture):
    path, changes, directory = lecture
    keyframes, stats = extract_keyframes(
        path, directory / "out", frame_interval=2.0, min_gap_seconds=5.0
    )
    detected = [k for k in keyframes if k.reason == "board_change"]
    assert len(detected) == len(changes), stats


def test_keyframes_sit_just_before_each_change(lecture):
    """The fullest board is the moment before the wipe, not after."""
    path, changes, directory = lecture
    keyframes, _ = extract_keyframes(
        path, directory / "out2", frame_interval=2.0, min_gap_seconds=5.0
    )
    for change in changes:
        before = [k.timestamp for k in keyframes if k.timestamp <= change]
        assert before, f"no keyframe before the change at {change}s"
        gap = change - max(before)
        assert 0 < gap <= 2.5, f"keyframe for {change}s was {gap}s early"


def test_saved_frames_hold_more_writing_than_post_wipe_frames(lecture):
    """Guards against saving the wrong side of the boundary: a wiped board."""
    import cv2

    path, changes, directory = lecture
    keyframes, _ = extract_keyframes(
        path, directory / "out3", frame_interval=2.0, min_gap_seconds=5.0
    )

    def chalk(image) -> int:
        region = cv2.cvtColor(image[40:300, 80:560], cv2.COLOR_BGR2GRAY)
        return int((region > 180).sum())

    capture = cv2.VideoCapture(str(path))
    fps = capture.get(cv2.CAP_PROP_FPS)
    saved = [chalk(cv2.imread(k.path)) for k in keyframes
             if k.reason == "board_change"]
    after = []
    for change in changes:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int((change + 1.0) * fps))
        ok, frame = capture.read()
        if ok:
            after.append(chalk(frame))
    capture.release()

    assert min(saved) > max(after), (
        f"saved frames ({saved}) must hold more writing than post-wipe ones ({after})"
    )


def test_the_final_board_state_is_always_captured(lecture):
    """The last state ends with no change, so it needs explicit handling."""
    path, _, directory = lecture
    keyframes, _ = extract_keyframes(
        path, directory / "out4", frame_interval=2.0, min_gap_seconds=5.0
    )
    assert any(k.reason == "final_state" for k in keyframes)


def test_min_gap_suppresses_crowded_keyframes(lecture):
    path, _, directory = lecture
    keyframes, _ = extract_keyframes(
        path, directory / "out5", frame_interval=2.0, min_gap_seconds=30.0
    )
    changes = [k.timestamp for k in keyframes if k.reason == "board_change"]
    for earlier, later in zip(changes, changes[1:]):
        assert later - earlier >= 30.0


def test_max_keyframes_is_respected(lecture):
    path, _, directory = lecture
    keyframes, _ = extract_keyframes(
        path, directory / "out6", frame_interval=2.0,
        min_gap_seconds=1.0, max_keyframes=2,
    )
    assert len([k for k in keyframes if k.reason == "board_change"]) <= 2


def test_a_fixed_threshold_misses_what_adaptive_finds(lecture):
    """Documents why the default is adaptive: the config's nominal 0.85 fails."""
    path, changes, directory = lecture
    fixed, _ = extract_keyframes(
        path, directory / "out7", frame_interval=2.0, min_gap_seconds=5.0,
        adaptive=False, ssim_threshold=0.85,
    )
    adaptive, _ = extract_keyframes(
        path, directory / "out8", frame_interval=2.0, min_gap_seconds=5.0,
    )
    fixed_changes = len([k for k in fixed if k.reason == "board_change"])
    adaptive_changes = len([k for k in adaptive if k.reason == "board_change"])
    assert fixed_changes == 0, "a real wipe scores ~0.07, well under 0.15"
    assert adaptive_changes == len(changes)


def test_stats_describe_the_run(lecture):
    path, _, directory = lecture
    _, stats = extract_keyframes(path, directory / "out9", frame_interval=2.0)
    assert stats["samples"] > 0
    assert stats["max_change_score"] > stats["mean_change_score"]
    assert "adaptive" in stats["threshold_mode"]


def test_a_missing_video_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        extract_keyframes(tmp_path / "nope.mp4", tmp_path / "out")
