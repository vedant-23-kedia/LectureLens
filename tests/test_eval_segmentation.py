"""Tests for segmentation scoring and domain-prompt building."""

import pytest

from lecturelens.evaluation.eval_segmentation import (
    boundary_prf,
    score_segmentation,
    window_diff,
)
from lecturelens.nlp.domain_vocab import build_prompt, phrases_from_metadata


# ---------------------------------------------------------------- boundary PRF

def test_exact_match_scores_perfectly():
    p, r, f1, offsets = boundary_prf([100.0, 200.0], [100.0, 200.0], tolerance=20)
    assert (p, r, f1) == (1.0, 1.0, 1.0)
    assert offsets == [0.0, 0.0]


def test_a_near_miss_inside_tolerance_counts():
    p, r, _, offsets = boundary_prf([108.0], [100.0], tolerance=20)
    assert (p, r) == (1.0, 1.0)
    assert offsets == [8.0]


def test_a_miss_outside_tolerance_does_not_count():
    p, r, f1, _ = boundary_prf([130.0], [100.0], tolerance=20)
    assert (p, r, f1) == (0.0, 0.0, 0.0)


def test_matching_is_one_to_one():
    """Two predictions must not both take credit for one reference boundary."""
    p, r, _, _ = boundary_prf([98.0, 102.0], [100.0], tolerance=20)
    assert r == 1.0
    assert p == 0.5, "the second prediction is a false positive"


def test_under_segmentation_shows_as_low_recall():
    p, r, _, _ = boundary_prf([100.0], [100.0, 300.0, 500.0], tolerance=20)
    assert p == 1.0 and r == pytest.approx(1 / 3)


def test_over_segmentation_shows_as_low_precision():
    p, r, _, _ = boundary_prf([100.0, 300.0, 500.0], [100.0], tolerance=20)
    assert r == 1.0 and p == pytest.approx(1 / 3)


@pytest.mark.parametrize(
    "hyp,ref,expected",
    [([], [], (1.0, 1.0, 1.0)), ([100.0], [], (0.0, 0.0, 0.0)), ([], [100.0], (0.0, 0.0, 0.0))],
)
def test_empty_inputs(hyp, ref, expected):
    assert boundary_prf(hyp, ref)[:3] == expected


# ----------------------------------------------------------------- WindowDiff

def test_window_diff_is_zero_for_identical_segmentations():
    assert window_diff([100.0, 300.0], [100.0, 300.0], total=600.0) == 0.0


def test_window_diff_penalises_a_far_miss_more_than_a_near_one():
    near = window_diff([110.0], [100.0], total=600.0)
    far = window_diff([500.0], [100.0], total=600.0)
    assert near < far, "being a little wrong must score better than being very wrong"


def test_window_diff_handles_zero_duration():
    assert window_diff([1.0], [1.0], total=0.0) == 0.0


# -------------------------------------------------------------- whole scoring

def test_trivial_start_and_end_boundaries_are_excluded():
    """Every segmentation agrees the lecture starts at 0; that is not a win."""
    score = score_segmentation([0.0, 900.0], [0.0, 900.0], total_duration=900.0)
    assert score.hypothesis_count == 0
    assert score.reference_count == 0


def test_score_reports_counts_and_mean_offset():
    score = score_segmentation(
        [0.0, 105.0, 400.0], [0.0, 100.0, 410.0], total_duration=900.0, tolerance=20
    )
    assert score.hypothesis_count == 2 and score.reference_count == 2
    assert score.f1 == 1.0
    assert score.mean_offset == pytest.approx(7.5)
    assert "F1=100%" in score.summary()


def test_the_reference_lecture_result_is_reproduced():
    """Guards the measured Phase 1 number against regressions."""
    predicted = [0, 65, 108, 191, 254, 310, 400, 530, 570, 664, 742, 804]
    reference = [0, 64, 119, 207, 272, 320, 410, 484, 524, 586, 650, 748, 811]
    score = score_segmentation(
        [float(x) for x in predicted], [float(x) for x in reference],
        total_duration=900.0, tolerance=20.0,
    )
    assert score.precision >= 0.9
    assert score.recall >= 0.8


# ------------------------------------------------------------- domain prompt

METADATA = {
    "title": "Ray Optics In 15 Minutes | Rapid Revision JEE NEET | Class 12 Physics",
    "tags": ["ray optics", "ray optics class 12", "ray optics class 12 physics"],
    "chapters": [
        {"start": 0.0, "end": 64.0, "title": "Introduction to ray optics"},
        {"start": 64.0, "end": 119.0, "title": "Total internal reflection"},
    ],
}


def test_subject_terms_reach_the_prompt():
    prompt = build_prompt(METADATA)
    assert "Ray Optics" in prompt
    assert "JEE NEET" in prompt
    assert "Total internal reflection" in prompt, "chapter titles name exact terms"
    assert prompt.endswith(".")


def test_redundant_seo_tags_are_collapsed():
    """'ray optics class 12 physics' subsumes 'ray optics class 12'."""
    phrases = [p.lower() for p in phrases_from_metadata(METADATA)]
    contained = [
        a for i, a in enumerate(phrases)
        for b in phrases[:i] + phrases[i + 1:] if a in b
    ]
    assert not contained, f"redundant phrases survived: {contained}"


def test_prompt_is_bounded_in_length():
    metadata = {"title": "x", "tags": [f"unique topic number {i}" for i in range(200)]}
    assert len(build_prompt(metadata)) <= 460


def test_no_metadata_yields_no_prompt():
    assert build_prompt({}) == ""
    assert build_prompt({"title": "", "tags": []}) == ""


def test_hand_supplied_terms_are_included():
    prompt = build_prompt({"title": "Quantum Mechanics"}, extra_terms=["Hamiltonian"])
    assert "Hamiltonian" in prompt
