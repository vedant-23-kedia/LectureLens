"""Tests for the board-router training set and the distillation split.

The model training itself is not run here - that belongs in the notebook and
takes minutes. What is tested is everything that decides *what the model learns
from*, because those are the parts that can be silently wrong: a gold crop
leaking into training would make the reported accuracy meaningless, and a
mis-parsed manifest would train on the wrong labels without failing.
"""

from __future__ import annotations

import json

import pytest

from lecturelens.routers.train_board_router import (
    LABELS,
    CropRow,
    _datasets,
    collect_crops,
    load_gold,
    read_manifest,
    write_manifest,
)


def crop_row(path: str, label: str = "printed", confidence: float = 0.8) -> CropRow:
    scores = {name: 0.1 for name in LABELS}
    scores[label] = confidence
    return CropRow(
        path=path, video_id="vid", board=0, order=0, area_fraction=0.2,
        teacher_label=label, teacher_confidence=confidence, scores=scores,
    )


# -------------------------------------------------------------------- manifest

def test_manifest_round_trips(tmp_path):
    rows = [crop_row("a.png", "equation", 0.6), crop_row("b.png", "diagram", 0.9)]
    path = tmp_path / "manifest.csv"
    write_manifest(rows, path)

    loaded = read_manifest(path)
    assert [r.path for r in loaded] == ["a.png", "b.png"]
    assert loaded[0].teacher_label == "equation"
    assert loaded[0].teacher_confidence == pytest.approx(0.6)


def test_manifest_keeps_the_whole_score_vector(tmp_path):
    """Distillation trains on the distribution, so it must survive the round trip.

    If only the winning label were stored, the student would be trained on hard
    labels and would learn to be confident where CLIP was not - which silently
    disables the ambiguity hedge downstream.
    """
    row = crop_row("a.png", "equation", 0.45)
    row.scores = {"equation": 0.45, "handwriting": 0.40, "printed": 0.1, "diagram": 0.05}
    path = tmp_path / "m.csv"
    write_manifest([row], path)

    loaded = read_manifest(path)[0]
    assert loaded.scores["handwriting"] == pytest.approx(0.40)
    assert sum(loaded.scores.values()) == pytest.approx(1.0, abs=1e-6)


def test_manifest_has_a_column_per_class(tmp_path):
    path = tmp_path / "m.csv"
    write_manifest([crop_row("a.png")], path)
    header = path.read_text(encoding="utf-8").splitlines()[0]
    for label in LABELS:
        assert f"score_{label}" in header


# ---------------------------------------------------------------- collection

def test_collect_crops_reads_cached_routes(tmp_path):
    crop = tmp_path / "cache" / "vid" / "regions" / "board_000_r00.png"
    crop.parent.mkdir(parents=True)
    crop.write_bytes(b"not really a png, but it exists")

    route_file = tmp_path / "cache" / "vid" / "board_route.json"
    route_file.write_text(json.dumps({"routes": [{
        "index": 0, "timestamp": 1.0, "label": "printed", "confidence": 0.8,
        "regions": [{
            "order": 0, "path": str(crop), "area_fraction": 0.3,
            "label": "equation", "confidence": 0.7,
            "scores": {"equation": 0.7, "printed": 0.3},
        }],
    }]}), encoding="utf-8")

    rows = collect_crops(tmp_path / "cache")
    assert len(rows) == 1
    assert rows[0].teacher_label == "equation"
    assert rows[0].video_id == "vid"


def test_collect_crops_skips_missing_files(tmp_path):
    route_file = tmp_path / "cache" / "vid" / "board_route.json"
    route_file.parent.mkdir(parents=True)
    route_file.write_text(json.dumps({"routes": [{
        "index": 0, "timestamp": 1.0, "label": "printed", "confidence": 0.8,
        "regions": [{"order": 0, "path": str(tmp_path / "gone.png"),
                     "area_fraction": 0.3, "label": "printed",
                     "confidence": 0.7, "scores": {}}],
    }]}), encoding="utf-8")
    assert collect_crops(tmp_path / "cache") == []


def test_collect_crops_on_an_empty_cache(tmp_path):
    (tmp_path / "cache").mkdir()
    assert collect_crops(tmp_path / "cache") == []


# -------------------------------------------------------------------- the gold

def test_load_gold_keys_by_path(tmp_path):
    path = tmp_path / "gold.json"
    path.write_text(json.dumps({"labels": [
        {"path": "a/b.png", "label": "equation"},
    ]}), encoding="utf-8")
    assert load_gold(path) == {"a/b.png": "equation"}


def test_load_gold_drops_unusable_labels(tmp_path):
    """`skip` is for crops the four-class taxonomy cannot express.

    A marker tray or a blank strip is not printed, handwriting, equation or
    diagram, and scoring the router on one measures the taxonomy rather than
    the model.
    """
    path = tmp_path / "gold.json"
    path.write_text(json.dumps({"labels": [
        {"path": "a.png", "label": "equation"},
        {"path": "b.png", "label": "skip"},
        {"path": "c.png", "label": ""},
    ]}), encoding="utf-8")
    assert set(load_gold(path)) == {"a.png"}


def test_load_gold_accepts_a_bare_list(tmp_path):
    path = tmp_path / "gold.json"
    path.write_text(json.dumps([{"path": "a.png", "label": "diagram"}]),
                    encoding="utf-8")
    assert load_gold(path) == {"a.png": "diagram"}


def test_missing_gold_file_is_empty_not_an_error(tmp_path):
    assert load_gold(tmp_path / "absent.json") == {}


# ---------------------------------------------------------------------- split

def test_gold_crops_never_appear_in_training():
    """The whole evaluation rests on this.

    If a hand-labelled crop were also trained on, the reported accuracy would
    measure memorisation rather than generalisation.
    """
    rows = [crop_row("a.png"), crop_row("b.png"), crop_row("c.png")]
    gold = {"b.png": "equation"}
    train, test = _datasets(rows, gold, LABELS)

    assert {r.path for r in train} == {"a.png", "c.png"}
    assert {r.path for r in test} == {"b.png"}
    assert not ({r.path for r in train} & set(gold))


def test_split_without_a_gold_set_leaves_nothing_to_test_on():
    train, test = _datasets([crop_row("a.png")], {}, LABELS)
    assert len(train) == 1 and test == []
