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


# ------------------------------------------- what the browser app shows

def test_the_fourteen_stages_become_four_things_a_person_can_follow():
    """A bar reading "Phase 3 - ocr_correct" tells somebody waiting nothing
    they can use."""
    from lecturelens.app_support import FRIENDLY_STEPS, friendly_step, step_number

    assert friendly_step("transcribe") == "Listening to the lecture"
    assert friendly_step("ocr") == "Reading what's written"
    assert friendly_step("export") == "Writing your notes"
    assert step_number("ocr") == (3, 4)

    # Every stage the pipeline runs belongs to exactly one step.
    from lecturelens import pipeline
    named = [m for _, members in FRIENDLY_STEPS for m in members]
    assert len(named) == len(set(named))
    for stage in pipeline.STAGES:
        assert stage.name in named, stage.name


def test_an_unknown_stage_still_says_something():
    from lecturelens.app_support import friendly_step
    assert friendly_step("something_new") == "Working"


# --------------------------------------------------- rendering the notes

def test_pictures_are_split_out_of_the_prose(tmp_path):
    """Streamlit cannot show a local image from inside a markdown string, so
    the document has to be handed to the right widget piece by piece."""
    from lecturelens.app_support import study_blocks

    md = ("## 1. Mirrors\n\nLight reflects.\n\n"
          "![Concave mirror](figures/a.png)\n*Concave mirror*\n\n"
          "More prose.")
    blocks = study_blocks(md, tmp_path)
    kinds = [k for k, _, _ in blocks]
    assert kinds == ["text", "image", "text"]
    assert blocks[1][2] == "Concave mirror"
    assert str(tmp_path) in blocks[1][1]
    # The italic caption became the image's caption, not a stray line.
    assert "*Concave mirror*" not in blocks[2][1]


def test_the_exported_title_block_is_not_drawn_twice(tmp_path):
    """The app draws the title and channel from the metadata, so rendering
    the file whole printed both of them again."""
    from lecturelens.app_support import strip_document_header

    md = ("# Ray Optics\n\n*Catalysis by Vedantu*\n\n"
          "## Contents\n\n1. [Mirrors](#1-mirrors)\n\n---\n\n"
          "## 1. Mirrors\n\nLight reflects.")
    out = strip_document_header(md)
    assert out.startswith("## 1. Mirrors")
    assert "# Ray Optics" not in out


def test_the_contents_list_is_dropped():
    """Its entries are anchor links into a markdown document and in
    Streamlit they lead nowhere. A dead link looks like a broken page."""
    from lecturelens.app_support import strip_document_header
    md = "# T\n\n## Contents\n\n1. [A](#a)\n2. [B](#b)\n\n## 1. A\n\nText."
    out = strip_document_header(md)
    assert "Contents" not in out and "(#a)" not in out
    assert "## 1. A" in out


def test_html_the_notes_use_for_small_print_is_removed():
    """Streamlit renders markdown with HTML off, so `<sub>` arrived on
    screen as literal angle brackets under every heading."""
    from lecturelens.app_support import strip_html_tags
    assert strip_html_tags("<sub>[Watch](x) 0:00</sub>") == "[Watch](x) 0:00"


def test_ordinary_words_are_not_mistaken_for_tags():
    from lecturelens.app_support import strip_html_tags
    for text in ("subtract and bring", "a submarine", "<subject>"):
        assert strip_html_tags(text) == text


# ------------------------------------------------------ naming a lecture

def test_a_title_loses_its_keyword_soup():
    """Uploaded titles carry everything the channel wants a search engine to
    see, and a list of those is unreadable."""
    from lecturelens.app_support import display_title
    assert display_title(
        "Ray Optics In 15 Minutes | Rapid Revision JEE NEET KVPY | Class 12"
    ) == "Ray Optics In 15 Minutes"


def test_a_title_that_is_only_a_tag_before_the_bar_is_kept_whole():
    from lecturelens.app_support import display_title
    assert display_title("NCERT | Class 10 History full chapter") == (
        "NCERT | Class 10 History full chapter")


def test_a_lecture_with_no_title_falls_back_to_its_id():
    from lecturelens.app_support import display_title
    assert display_title("", "abc123") == "abc123"


def test_the_headline_counts_what_the_reader_is_holding(tmp_path):
    """Not the pipeline's own stats: "off-topic dropped: 23" is a fact about
    the discourse router, not about the notes."""
    from lecturelens.app_support import lecture_headline
    (tmp_path / "notes.md").write_text(
        "# T\n\n## 1. A\n\n" + "word " * 400 + "\n\n![x](figures/a.png)\n\n"
        "## 2. B\n\ntext", encoding="utf-8")
    head = lecture_headline(tmp_path)
    assert head["topics"] == 2
    assert head["pictures"] == 1
    assert head["minutes_to_read"] >= 1
    assert head["has_pdf"] is False


# ------------------------------------------------ keeping the deploy light

def test_app_support_imports_nothing_heavy():
    """`deploy/requirements.txt` holds Streamlit and nothing else, because
    the deployed reader only needs helpers from this module. One convenience
    import of numpy here would break that deployment at `pip install`, with
    an error pointing nowhere near the cause.
    """
    import builtins
    import importlib
    import sys

    heavy = {"torch", "transformers", "cv2", "numpy", "mediapipe", "paddle",
             "paddleocr", "spacy", "sentence_transformers", "faster_whisper",
             "skimage", "sklearn", "pix2tex", "bert_score", "rouge_score"}
    real = builtins.__import__
    seen = []

    def guard(name, *args, **kwargs):
        if name.split(".")[0] in heavy:
            seen.append(name)
        return real(name, *args, **kwargs)

    for module in [m for m in sys.modules if m.startswith("lecturelens.app_support")]:
        del sys.modules[module]
    builtins.__import__ = guard
    try:
        importlib.import_module("lecturelens.app_support")
    finally:
        builtins.__import__ = real
    assert not seen, f"app_support pulled in {seen} at import time"


# ------------------------------------------------------ the demo view

def test_the_story_shows_all_four_steps(tmp_path):
    """The multimodal claim is invisible in a finished page of notes, so the
    demo view has to reconstruct it: what was said, what was written, what
    the speech repaired in the reading, and the note the two produced."""
    import json

    from lecturelens.app_support import pipeline_story

    (tmp_path / "fuse.json").write_text(json.dumps({"sections": [{
        "index": 0, "start": 0.0, "end": 60.0, "title": "Silk routes",
        "sentences": [{"text": "They traded silk.", "label": "explanation",
                       "start": 2.0}],
        "board_items": [{"content": "Silk Routes", "label": "printed",
                         "trust": "board", "path": "", "timestamp": 10.0}],
    }]}), encoding="utf-8")
    (tmp_path / "ocr_correct.json").write_text(json.dumps({"readings": [{
        "timestamp": 10.0,
        "regions": [{"correction": {"corrections": [
            {"original": "Centuary", "corrected": "Century",
             "source": "transcript_window", "score": 93.3}]}}],
    }]}), encoding="utf-8")
    (tmp_path / "notes.json").write_text(json.dumps({"sections": [
        {"index": 0, "summary": "The silk routes linked Asia to Europe."}]}),
        encoding="utf-8")

    story = pipeline_story(tmp_path, 0)
    assert story["spoken"][0]["label"] == "explanation"
    assert story["board"][0]["trust"] == "board"
    assert story["corrections"][0]["corrected"] == "Century"
    assert "silk routes" in story["note"].lower()


def test_corrections_outside_the_section_are_not_claimed(tmp_path):
    """Corrections are recorded per board and a section spans several, so
    they are gathered by timestamp. A fix from a later part of the lecture
    must not appear under this one."""
    import json

    from lecturelens.app_support import pipeline_story

    (tmp_path / "fuse.json").write_text(json.dumps({"sections": [
        {"index": 0, "start": 0.0, "end": 30.0, "sentences": [],
         "board_items": []}]}), encoding="utf-8")
    (tmp_path / "ocr_correct.json").write_text(json.dumps({"readings": [
        {"timestamp": 900.0, "regions": [{"correction": {"corrections": [
            {"original": "a", "corrected": "b", "source": "x", "score": 90}]}}]},
    ]}), encoding="utf-8")
    assert pipeline_story(tmp_path, 0)["corrections"] == []


def test_a_board_item_repeated_across_frames_is_shown_once(tmp_path):
    import json

    from lecturelens.app_support import pipeline_story

    (tmp_path / "fuse.json").write_text(json.dumps({"sections": [{
        "index": 0, "start": 0.0, "end": 60.0, "sentences": [],
        "board_items": [{"content": "Silk Routes", "path": ""}] * 4,
    }]}), encoding="utf-8")
    assert len(pipeline_story(tmp_path, 0)["board"]) == 1


def test_an_empty_cache_does_not_break_the_demo(tmp_path):
    from lecturelens.app_support import pipeline_story
    story = pipeline_story(tmp_path, 0)
    assert story["spoken"] == [] and story["board"] == []
    assert story["corrections"] == [] and story["note"] == ""


def test_the_quoted_numbers_match_the_result_tables():
    """Typed into the app so it opens in a presentation without first
    running an hour of cross-validation. This is what keeps them honest."""
    from pathlib import Path

    from lecturelens.app_support import headline_numbers

    results = Path(__file__).resolve().parent.parent / "evaluation" / "results"
    quoted = {name: value for name, value, _ in headline_numbers()}

    router = (results / "board_router_cv.txt").read_text(encoding="utf-8")
    assert quoted["Board router"] in router
    assert "70.3%" in router

    discourse = (results / "transcript_router_cv.txt").read_text(encoding="utf-8")
    assert quoted["Discourse router"] in discourse
    for baseline in ("39.9%", "22.1%"):
        assert baseline in discourse

    summarisers = (results / "summariser_comparison.txt").read_text(encoding="utf-8")
    assert "32.4%" in summarisers and "28.9%" in summarisers   # +3.5 points
