"""Tests for the logic behind the Streamlit app.

A Streamlit script reruns top to bottom on every interaction, which makes
anything written inside it hard to test and easy to break silently. These
cover the decisions - which lectures can be opened, what a missing artefact
should say, what happens when a stage throws - so the UI file can stay thin.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from lecturelens.app_support import (
    TAB_ARTEFACTS,
    chapter_rows,
    load_artefact,
    missing_message,
    plan_stages,
    processed_lectures,
    quiz_score,
    run_stages,
)


def make_cache(root, video_id, stages, title=None):
    directory = root / video_id
    directory.mkdir(parents=True, exist_ok=True)
    for stage in stages:
        (directory / f"{stage}.json").write_text("{}", encoding="utf-8")
    if title:
        (directory / "metadata.json").write_text(
            json.dumps({"title": title}), encoding="utf-8")
    return directory


class FakeStage:
    def __init__(self, name, phase=1, run=None):
        self.name = name
        self.phase = phase
        self.description = f"stage {name}"
        self.run = run

    @property
    def implemented(self):
        return self.run is not None


# --------------------------------------------------------- finding lectures

def test_processed_lectures_lists_what_is_cached(tmp_path):
    make_cache(tmp_path, "abc", ["clean", "notes"], title="Ray Optics")
    found = processed_lectures(tmp_path)
    assert len(found) == 1
    assert found[0]["title"] == "Ray Optics"
    assert found[0]["has_notes"]


def test_a_complete_lecture_is_offered_first(tmp_path):
    """So a demo can open a finished lecture instead of waiting for a rerun."""
    make_cache(tmp_path, "partial", ["clean"], title="Partial")
    make_cache(tmp_path, "full", ["clean", "notes", "quiz", "concept_map"],
               title="Full")
    assert processed_lectures(tmp_path)[0]["video_id"] == "full"


def test_an_empty_cache_directory_is_ignored(tmp_path):
    (tmp_path / "empty").mkdir()
    assert processed_lectures(tmp_path) == []


def test_the_directory_name_stands_in_for_a_missing_title(tmp_path):
    make_cache(tmp_path, "abc123", ["clean"])
    assert processed_lectures(tmp_path)[0]["title"] == "abc123"


def test_unreadable_metadata_does_not_break_the_listing(tmp_path):
    directory = make_cache(tmp_path, "abc", ["clean"])
    (directory / "metadata.json").write_text("{not json", encoding="utf-8")
    assert processed_lectures(tmp_path)[0]["video_id"] == "abc"


# -------------------------------------------------------------- artefacts

def test_loading_a_missing_artefact_returns_none(tmp_path):
    assert load_artefact(tmp_path, "notes") is None


def test_a_corrupt_artefact_returns_none_rather_than_raising(tmp_path):
    (tmp_path / "notes.json").write_text("{broken", encoding="utf-8")
    assert load_artefact(tmp_path, "notes") is None


def test_every_tab_names_the_stage_that_fills_it():
    """So "nothing here" becomes something the reader can act on."""
    for tab, stage in TAB_ARTEFACTS.items():
        message = missing_message(tab, "abc123")
        assert stage in message
        assert "--stages" in message


# ------------------------------------------------------------------ running

def test_plan_stages_skips_what_is_not_built():
    stages = [FakeStage("a", run=lambda ctx: 1), FakeStage("b")]
    assert [s.name for s in plan_stages(stages)] == ["a"]


def test_plan_stages_honours_a_selection():
    stages = [FakeStage(n, run=lambda ctx: 1) for n in ("a", "b", "c")]
    assert [s.name for s in plan_stages(stages, ["a", "c"])] == ["a", "c"]


def test_a_failing_stage_does_not_stop_the_run():
    """A lecture whose board cannot be read should still produce its notes.

    An app that shows nothing because one expert crashed is worse than one
    that shows most of the lecture and says what is missing.
    """
    def boom(ctx):
        raise RuntimeError("pix2tex exploded")

    ctx = SimpleNamespace(results={})
    outcome = run_stages(ctx, [
        FakeStage("ocr", run=boom),
        FakeStage("notes", run=lambda c: {"sections": []}),
    ])
    assert "ocr" in outcome["failures"]
    assert "pix2tex exploded" in outcome["failures"]["ocr"]
    assert "notes" in outcome["results"]


def test_progress_is_reported_for_every_stage():
    seen = []
    ctx = SimpleNamespace(results={})
    run_stages(ctx, [FakeStage(n, run=lambda c: 1) for n in ("a", "b")],
               on_progress=seen.append)
    assert [p.name for p in seen] == ["a", "b", "done"]
    assert seen[-1].fraction == 1.0


def test_results_are_threaded_into_the_context():
    """Later stages read earlier ones from ctx.results."""
    ctx = SimpleNamespace(results={})
    run_stages(ctx, [FakeStage("clean", run=lambda c: {"sentences": []})])
    assert "clean" in ctx.results


# ------------------------------------------------------------------ display

def test_chapters_use_the_note_titles_when_they_exist():
    rows = chapter_rows(
        {"sections": [{"index": 0, "start": 65.0, "sentences": [1, 2]}]},
        {"sections": [{"index": 0, "title": "Plane mirrors"}]},
        "abc123",
    )
    assert rows[0]["Section"] == "Plane mirrors"
    assert rows[0]["Time"] == "1:05"
    assert "t=65s" in rows[0]["Link"]


def test_chapters_fall_back_to_a_number():
    rows = chapter_rows(
        {"sections": [{"index": 2, "start": 0.0, "sentences": []}]}, None, None)
    assert rows[0]["Section"] == "Section 3"
    assert rows[0]["Link"] == ""


# --------------------------------------------------------------- the quiz

def test_scoring_counts_correct_answers():
    questions = [{"answer": "a"}, {"answer": "b"}]
    score = quiz_score(questions, {0: "a", 1: "b"})
    assert score["correct"] == 2 and score["percent"] == 100.0


def test_an_unanswered_question_is_wrong_not_skipped():
    """Otherwise answering one question correctly scores 100%."""
    score = quiz_score([{"answer": "a"}, {"answer": "b"}], {0: "a"})
    assert score["correct"] == 1
    assert score["total"] == 2
    assert score["answered"] == 1
    assert score["percent"] == 50.0


def test_scoring_an_empty_quiz_does_not_divide_by_zero():
    assert quiz_score([], {})["percent"] == 0.0
