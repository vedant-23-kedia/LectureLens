"""Tests for the Colab GPU bundle.

The bundle exists because pix2tex took about ten minutes per region on this
CPU, and one lecture has 32 equation regions. The part worth testing is not the
zipping but the path rewriting: the cache stores absolute paths, which are
correct locally and useless the moment a file is opened on another machine. A
Windows path does not resolve on Colab's Linux, so without this every board
read would fail - which is exactly what the first bundle would have done.
"""

from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.make_gpu_bundle import (  # noqa: E402
    NEEDED_DIRS,
    PATH_KEYS,
    RESULT_JSON,
    rewrite_paths,
)


def windows_style(video_id: str, folder: str, name: str) -> str:
    return (chr(92).join(
        ["C:", "Users", "vedan", "NLP project", "data", "cache", video_id,
         folder, name]))


# ------------------------------------------------------------ going outwards

def test_a_board_path_becomes_relative_to_the_bundle():
    data = {"boards": [{"path": windows_style("abc", "boards", "board_001.png")}]}
    out = rewrite_paths(data, "abc", to_relative=True)
    assert out["boards"][0]["path"] == "cache/abc/boards/board_001.png"


def test_a_region_path_becomes_relative_too():
    data = {"routes": [{"regions": [
        {"path": windows_style("abc", "regions", "board_001_r01.png")}]}]}
    out = rewrite_paths(data, "abc", to_relative=True)
    assert out["routes"][0]["regions"][0]["path"] == \
        "cache/abc/regions/board_001_r01.png"


def test_rewriting_reaches_paths_nested_at_any_depth():
    """board_route nests regions inside routes, so a shallow pass would leave
    the region crops - the files the OCR experts actually open - absolute."""
    data = {"a": {"b": [{"c": [{"path":
            windows_style("abc", "regions", "r.png")}]}]}}
    out = rewrite_paths(data, "abc", to_relative=True)
    assert out["a"]["b"][0]["c"][0]["path"] == "cache/abc/regions/r.png"


def test_a_path_outside_the_uploaded_folders_is_left_alone():
    """The raw video and the raw keyframes are deliberately not uploaded, and
    nothing in these four stages opens them - `source_keyframe` is written as
    provenance and never read. Rewriting it would invent a file that is not
    there."""
    original = windows_style("abc", "keyframes", "kf_000.png")
    data = {"boards": [{"source_keyframe": original}]}
    out = rewrite_paths(data, "abc", to_relative=True)
    assert out["boards"][0]["source_keyframe"] == original


def test_non_path_strings_are_untouched():
    """`content` holds OCR output, which can look like anything at all."""
    data = {"regions": [{"content": "C:/Users is not a path here",
                         "used_label": "printed"}]}
    out = rewrite_paths(data, "abc", to_relative=True)
    assert out["regions"][0]["content"] == "C:/Users is not a path here"


# ------------------------------------------------------------ coming back

def test_a_relative_path_becomes_local_again(tmp_path):
    data = {"readings": [{"path": "cache/abc/boards/board_001.png"}]}
    out = rewrite_paths(data, "abc", to_relative=False, cache_root=tmp_path)
    assert Path(out["readings"][0]["path"]) == \
        tmp_path / "abc" / "boards" / "board_001.png"


def test_the_rewriting_round_trips(tmp_path):
    """What goes out and comes back must land where it started, or the app's
    board tab shows broken images for the one lecture this was run on."""
    cache_root = tmp_path / "cache"
    original = str(cache_root / "abc" / "regions" / "r01.png")
    data = {"readings": [{"regions": [{"path": original}]}]}

    away = rewrite_paths(json.loads(json.dumps(data)), "abc", to_relative=True)
    back = rewrite_paths(away, "abc", to_relative=False, cache_root=cache_root)

    assert Path(back["readings"][0]["regions"][0]["path"]) == Path(original)


def test_a_posix_path_rewrites_as_well_as_a_windows_one(tmp_path):
    """The notebook runs on Linux, so what comes back is POSIX."""
    data = {"readings": [{"path": "/content/work/cache/abc/boards/b.png"}]}
    out = rewrite_paths(data, "abc", to_relative=False, cache_root=tmp_path)
    assert Path(out["readings"][0]["path"]) == tmp_path / "abc" / "boards" / "b.png"


# --------------------------------------------------------------- the contract

def test_the_folders_sent_and_the_keys_rewritten_agree():
    """Rewriting only applies to paths inside the uploaded folders, so a
    folder added to the bundle without being listed here would ship absolute
    paths and fail on Colab."""
    assert "boards" in NEEDED_DIRS and "regions" in NEEDED_DIRS
    assert "path" in PATH_KEYS


def test_the_results_are_the_four_gpu_stages():
    assert RESULT_JSON == ("ocr", "ocr_correct", "align", "fuse")


# ------------------------------------------------------------- the real zip

@pytest.mark.skipif(
    not (Path(__file__).resolve().parent.parent
         / "fSBg_3qTmwI_gpu_bundle.zip").exists(),
    reason="bundle not built; run scripts/make_gpu_bundle.py",
)
def test_the_built_bundle_has_no_absolute_paths_to_images_it_ships():
    """The check that would have caught the first bundle."""
    root = Path(__file__).resolve().parent.parent
    with zipfile.ZipFile(root / "fSBg_3qTmwI_gpu_bundle.zip") as archive:
        route = json.loads(
            archive.read("cache/fSBg_3qTmwI/board_route.json").decode("utf-8"))

    paths = [r["path"] for r in route["routes"]]
    paths += [g["path"] for r in route["routes"] for g in r["regions"]]
    assert paths
    for path in paths:
        assert path.startswith("cache/"), path
        assert ":" not in path and chr(92) not in path, path


# ------------------------------------------- merging a teammate's labels

def test_a_returned_label_matches_our_copy_of_the_same_crop():
    """The bug the first real merge would have hit.

    The bundle rewrites paths to be relative, so a teammate's labels come
    back saying `cache/<lecture>/regions/x.png` while ours say the full local
    path. Keying on the string made all 295 returned labels look new - the
    merge would have doubled the gold file with entries whose paths resolve
    nowhere on this machine.
    """
    from scripts.make_labeling_bundle import crop_key

    theirs = "cache/DHG61XPuWyk/regions/board_000_r00.png"
    ours = (chr(92).join(["C:", "Users", "vedan", "NLP project", "data",
                          "cache", "DHG61XPuWyk", "regions",
                          "board_000_r00.png"]))
    assert crop_key(theirs) == crop_key(ours)


def test_the_same_file_name_in_two_lectures_is_two_crops():
    """board_000_r00.png exists in every lecture, so the bare name is not an
    identity - keying on it would merge one lecture's label onto another's."""
    from scripts.make_labeling_bundle import crop_key

    assert crop_key("cache/lectureA/regions/board_000_r00.png") != \
        crop_key("cache/lectureB/regions/board_000_r00.png")


def test_merging_keeps_our_path_when_taking_their_label(tmp_path):
    """Their judgement, our path: the entry must stay openable here."""
    import json

    from scripts.make_labeling_bundle import merge

    labels = tmp_path / "labels"
    labels.mkdir()
    local = str(tmp_path / "cache" / "vid" / "regions" / "r.png")
    (labels / "board_regions_gold.json").write_text(json.dumps({"labels": [
        {"path": local, "video_id": "vid", "board": 0, "order": 0,
         "label": "equation", "teacher_label": "equation"}]}), encoding="utf-8")

    incoming = tmp_path / "incoming"
    incoming.mkdir()
    (incoming / "board_regions_gold.json").write_text(json.dumps({"labels": [
        {"path": "cache/vid/regions/r.png", "video_id": "vid", "board": 0,
         "order": 0, "label": "handwriting"}]}), encoding="utf-8")

    merge(incoming, labels)

    after = json.loads(
        (labels / "board_regions_gold.json").read_text(encoding="utf-8"))
    assert len(after["labels"]) == 1, "the same crop must not appear twice"
    assert after["labels"][0]["label"] == "handwriting"      # theirs wins
    assert after["labels"][0]["path"] == local               # our path kept


def test_merging_adds_a_crop_we_never_labelled(tmp_path):
    import json

    from scripts.make_labeling_bundle import merge

    labels = tmp_path / "labels"
    labels.mkdir()
    (labels / "board_regions_gold.json").write_text(
        json.dumps({"labels": []}), encoding="utf-8")
    incoming = tmp_path / "incoming"
    incoming.mkdir()
    (incoming / "board_regions_gold.json").write_text(json.dumps({"labels": [
        {"path": "cache/vid/regions/new.png", "video_id": "vid", "board": 1,
         "order": 0, "label": "diagram"}]}), encoding="utf-8")

    merge(incoming, labels)
    after = json.loads(
        (labels / "board_regions_gold.json").read_text(encoding="utf-8"))
    assert [e["label"] for e in after["labels"]] == ["diagram"]
