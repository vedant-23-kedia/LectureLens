"""Tests for the quiz rating summary.

The arithmetic here is simple and easy to report misleadingly, which is what
these pin: that the three dimensions stay separate, that unrated questions do
not count as zeros, and that a quiz with a good mean and several wrong
questions is not described as good.
"""

from __future__ import annotations

import json

from lecturelens.evaluation.eval_quiz import (
    DIMENSIONS,
    UNUSABLE_BELOW,
    load_ratings,
    put_rating,
    report,
    save_ratings,
    summarise,
)


def quiz(*blooms):
    return {"questions": [{"question": f"q{i}", "bloom": b}
                          for i, b in enumerate(blooms)]}


def ratings(**by_index):
    return {"ratings": {str(k): v for k, v in by_index.items()}}


def test_the_dimensions_are_averaged_separately():
    """A quiz can be perfectly relevant and factually wrong; one blended
    number would hide exactly the failure worth reporting."""
    summary = summarise(
        quiz("remember", "understand"),
        ratings(**{"0": {"relevance": 5, "correctness": 1, "difficulty": 3},
                   "1": {"relevance": 5, "correctness": 1, "difficulty": 3}}),
    )
    assert summary["means"]["relevance"] == 5.0
    assert summary["means"]["correctness"] == 1.0


def test_unrated_questions_are_not_counted_as_zero():
    """Otherwise a half-rated quiz looks terrible rather than half-rated."""
    summary = summarise(quiz("remember", "apply", "apply"),
                        ratings(**{"0": {"correctness": 4}}))
    assert summary["means"]["correctness"] == 4.0
    assert summary["rated"] == 1
    assert summary["questions"] == 3


def test_ratings_are_broken_down_by_bloom_level():
    """The generator aims at three levels, and whether the harder ones
    degrade is the interesting question."""
    summary = summarise(
        quiz("remember", "apply"),
        ratings(**{"0": {"correctness": 5}, "1": {"correctness": 2}}),
    )
    assert summary["by_bloom"]["remember"]["correctness"] == 5.0
    assert summary["by_bloom"]["apply"]["correctness"] == 2.0


def test_doubtful_questions_are_counted_not_just_averaged():
    """Four out of five with one in three factually wrong is not usable."""
    summary = summarise(
        quiz("remember", "remember", "remember"),
        ratings(**{"0": {"correctness": 5}, "1": {"correctness": 5},
                   "2": {"correctness": 1}}),
    )
    assert summary["unusable"] == 1
    assert summary["unusable_share"] == round(1 / 3, 3)
    assert summary["means"]["correctness"] > 3, "the mean alone looks fine"


def test_the_threshold_is_on_correctness_not_difficulty():
    """An easy question is not a wrong one."""
    summary = summarise(quiz("remember"),
                        ratings(**{"0": {"correctness": 5, "difficulty": 1}}))
    assert summary["unusable"] == 0


def test_nothing_rated_reports_so_rather_than_dividing_by_zero():
    summary = summarise(quiz("remember"), ratings())
    assert summary["rated"] == 0
    assert summary["unusable_share"] is None
    assert "nothing rated" in report(summary)


def test_the_report_leads_with_the_doubtful_share():
    summary = summarise(
        quiz("remember", "apply"),
        ratings(**{"0": {"relevance": 4, "correctness": 5, "difficulty": 3},
                   "1": {"relevance": 4, "correctness": 1, "difficulty": 4}}),
    )
    text = report(summary)
    assert "factually doubtful" in text
    assert str(UNUSABLE_BELOW) in text


def test_a_rating_round_trips(tmp_path):
    path = tmp_path / "r.json"
    store = put_rating({"ratings": {}}, 3,
                       {"relevance": 5, "correctness": 4, "difficulty": 2})
    save_ratings(path, store)
    assert load_ratings(path)["ratings"]["3"]["correctness"] == 4


def test_unknown_dimensions_are_dropped():
    store = put_rating({"ratings": {}}, 0,
                       {"correctness": 4, "vibes": 5})
    assert set(store["ratings"]["0"]) <= set(DIMENSIONS)


def test_a_missing_ratings_file_reads_as_empty(tmp_path):
    assert load_ratings(tmp_path / "nope.json")["ratings"] == {}


def test_a_corrupt_ratings_file_does_not_lose_the_session(tmp_path):
    path = tmp_path / "r.json"
    path.write_text("{broken", encoding="utf-8")
    assert load_ratings(path)["ratings"] == {}
