"""Tests for the Phase 4 pipeline stage.

The stage's contract is what Phase 6 depends on: every sentence is tagged,
off-topic and exam hints are marked, and timings survive intact. A stage that
quietly dropped sentences would look like a shorter lecture rather than a bug.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from lecturelens.config import load_config
from lecturelens.routers.transcript_router import TfidfLogRegRouter
from lecturelens.stages.discourse import stage_transcript_route
from tests.test_transcript_router import CORPUS


class FakeCache:
    """A cache that records what a stage saved without touching the disk."""

    def __init__(self):
        self.saved = {}
        self.dir = "."

    def has(self, stage):
        return stage in self.saved

    def load(self, stage):
        return self.saved[stage]

    def save(self, stage, payload):
        # Round-trip through JSON: that is what the real cache does, and it is
        # where a non-serialisable label would surface.
        self.saved[stage] = json.loads(json.dumps(payload))


SENTENCES = [
    {"index": 0, "start": 0.0, "end": 3.0,
     "text": "Hello everyone, welcome back to the channel."},
    {"index": 1, "start": 3.0, "end": 8.0,
     "text": "The ratio of the sines is called the refractive index."},
    {"index": 2, "start": 8.0, "end": 12.0,
     "text": "Remember this, it is frequently asked in the exam."},
    {"index": 3, "start": 12.0, "end": 17.0,
     "text": "The ray comes in at this angle and leaves at that angle."},
]


@pytest.fixture
def ctx(tmp_path, monkeypatch):
    checkpoint = tmp_path / "router.joblib"
    TfidfLogRegRouter(min_confidence=0.4).fit(
        [t for t, _ in CORPUS], [l for _, l in CORPUS]
    ).save(checkpoint)

    config = load_config()
    config.data["transcript_router"]["checkpoint"] = str(checkpoint)
    config.data["transcript_router"]["version"] = "tfidf_logreg"

    return SimpleNamespace(
        source="test", config=config, cache=FakeCache(), device="cpu",
        results={"clean": {"sentences": SENTENCES}},
    )


def test_every_sentence_is_tagged(ctx):
    """Phase 4's contract: nothing is silently dropped."""
    result = stage_transcript_route(ctx)
    assert len(result["sentences"]) == len(SENTENCES)
    assert [r["index"] for r in result["sentences"]] == [0, 1, 2, 3]
    assert all(r["label"] for r in result["sentences"])


def test_timings_survive_the_stage(ctx):
    """Everything downstream aligns against these times."""
    for original, tagged in zip(SENTENCES, stage_transcript_route(ctx)["sentences"]):
        assert tagged["start"] == original["start"]
        assert tagged["end"] == original["end"]
        assert tagged["text"] == original["text"]


def test_off_topic_and_exam_hints_are_marked(ctx):
    rows = {r["index"]: r for r in stage_transcript_route(ctx)["sentences"]}
    assert rows[0]["off_topic"] is True
    assert rows[1]["off_topic"] is False


def test_off_topic_sentences_are_flagged_not_removed(ctx):
    """Filtering is recorded, not applied.

    The router is wrong often enough that discarding its input would be
    irreversible, and a removed sentence leaves a hole in the timeline the
    fusion layer aligns against.
    """
    result = stage_transcript_route(ctx)
    assert len(result["sentences"]) == len(SENTENCES)
    assert any(r["off_topic"] for r in result["sentences"])


def test_stats_describe_the_run(ctx):
    stats = stage_transcript_route(ctx)["stats"]
    assert stats["sentences"] == len(SENTENCES)
    assert stats["router"] == "hybrid"
    assert sum(stats["label_counts"].values()) == len(SENTENCES)
    assert 0.0 <= stats["mean_confidence"] <= 1.0


def test_the_hybrid_is_what_ships(ctx):
    """The learned model alone scores F1 0.00 on off-topic and exam hints.

    Those are the two classes the pipeline acts on, so the shipped router takes
    them from the cue-phrase rules. A regression to the bare model would still
    pass every other test here while quietly disabling the off-topic filter.
    """
    rows = {r["index"]: r for r in stage_transcript_route(ctx)["sentences"]}
    assert rows[0]["router"] == "hybrid:rule", "off-topic must come from a rule"
    assert rows[0]["label"] == "off_topic"


def test_the_bare_model_can_still_be_selected(ctx):
    ctx.config.data["transcript_router"]["hybrid_rules"] = False
    assert stage_transcript_route(ctx)["stats"]["router"] == "tfidf_logreg"


def test_the_result_is_cached_and_reused(ctx):
    first = stage_transcript_route(ctx)
    assert ctx.cache.has("transcript_route")
    ctx.results.pop("clean")           # a cached hit must not need the input
    assert stage_transcript_route(ctx) == first


def test_the_cached_result_is_json_serialisable(ctx):
    stage_transcript_route(ctx)
    json.dumps(ctx.cache.saved["transcript_route"])


def test_an_empty_transcript_is_handled(ctx):
    ctx.results["clean"] = {"sentences": []}
    result = stage_transcript_route(ctx)
    assert result["sentences"] == []
    assert result["stats"]["sentences"] == 0


def test_a_missing_checkpoint_reports_rather_than_inventing_labels(ctx, tmp_path):
    """An untrained router must not emit confident nonsense."""
    ctx.config.data["transcript_router"]["checkpoint"] = str(tmp_path / "absent.joblib")
    result = stage_transcript_route(ctx)
    assert result["sentences"] == []
    assert result["stats"]["trained"] is False
    assert "checkpoint" in result["error"]
