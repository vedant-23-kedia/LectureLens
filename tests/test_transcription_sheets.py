"""Tests for the board-transcription sheets behind app/transcribe_app.py.

Two of these guard against losing someone's typing, which is the only
failure that really costs anything here - an hour of careful reading cannot
be reconstructed from anywhere. The rest guard the promotion rule, because a
half-finished sheet under the evaluation's filename is worse than no sheet
at all: an empty reference scores a perfect reading as 100% error.
"""

from __future__ import annotations

import json

from lecturelens.labeling_support import (
    finalise_transcriptions,
    load_transcriptions,
    put_transcription,
    save_transcriptions,
    transcription_done,
    transcription_final_path,
    transcription_progress,
    transcription_todo_path,
)


def sheet(tmp_path, entries, video_id="X"):
    path = transcription_todo_path(tmp_path, video_id)
    path.write_text(json.dumps({"video_id": video_id,
                                "transcriptions": entries}),
                    encoding="utf-8")
    return path


def blank(index, **extra):
    base = {"index": index, "timestamp": float(index * 10), "text": "",
            "slide_text": "", "partial": False, "note": "",
            "_ocr_input_image": f"board_{index:03d}_ocr_input.png",
            "_slide_image": f"board_{index:03d}_slide.png"}
    base.update(extra)
    return base


# ------------------------------------------------------------- the paths

def test_the_two_filenames_are_different():
    """The evaluation reads `board_text_<id>.json` and nothing else, which
    is what keeps a sheet in progress out of a CER number."""
    assert transcription_todo_path("/labels", "abc").name == (
        "board_text_abc.todo.json")
    assert transcription_final_path("/labels", "abc").name == (
        "board_text_abc.json")


# ------------------------------------------------------- recording a board

def test_both_readings_are_recorded(tmp_path):
    path = sheet(tmp_path, [blank(0), blank(1)])
    store = load_transcriptions(path)
    put_transcription(store, 1, "ocal length", "focal length")
    save_transcriptions(path, store)

    reloaded = load_transcriptions(path)["transcriptions"][1]
    assert reloaded["text"] == "ocal length"
    assert reloaded["slide_text"] == "focal length"


def test_an_identical_second_reading_is_still_stored(tmp_path):
    """On a clean slide nothing is hidden and the two are the same sentence
    typed twice. Storing it anyway is what tells "checked, they match" from
    "not done yet", and those mean opposite things for a CER number."""
    path = sheet(tmp_path, [blank(0)])
    store = load_transcriptions(path)
    put_transcription(store, 0, "In a Nutshell", "In a Nutshell")
    assert store["transcriptions"][0]["slide_text"] == "In a Nutshell"
    assert transcription_done(store["transcriptions"][0])


def test_an_unknown_index_changes_nothing(tmp_path):
    path = sheet(tmp_path, [blank(0)])
    store = load_transcriptions(path)
    put_transcription(store, 99, "typed", "typed")
    assert store["transcriptions"][0]["text"] == ""


def test_whitespace_only_is_not_a_reading(tmp_path):
    path = sheet(tmp_path, [blank(0)])
    store = load_transcriptions(path)
    put_transcription(store, 0, "   ", "\n ")
    assert not transcription_done(store["transcriptions"][0])


def test_one_reading_alone_is_not_done():
    assert not transcription_done({"text": "something", "slide_text": ""})
    assert not transcription_done({"text": "", "slide_text": "something"})


# ------------------------------------------------------------- progress

def test_progress_counts_only_finished_boards(tmp_path):
    path = sheet(tmp_path, [
        blank(0, text="a", slide_text="a"),
        blank(1, text="b"),
        blank(2),
    ])
    assert transcription_progress(load_transcriptions(path)) == (1, 3)


def test_an_empty_sheet_does_not_divide_by_zero():
    assert transcription_progress({"transcriptions": []}) == (0, 0)


# ------------------------------------------------------------- promotion

def test_a_finished_sheet_is_promoted(tmp_path):
    path = sheet(tmp_path, [blank(0, text="a", slide_text="a"),
                            blank(1, text="b", slide_text="b")])
    final = finalise_transcriptions(path)
    assert final is not None
    assert final.name == "board_text_X.json"
    assert len(load_transcriptions(final)["transcriptions"]) == 2


def test_a_half_finished_sheet_is_not_promoted(tmp_path):
    """The failure this prevents: an empty reference in a CER calculation
    scores a perfect reading as 100% error."""
    path = sheet(tmp_path, [blank(0, text="a", slide_text="a"), blank(1)])
    assert finalise_transcriptions(path) is None
    assert not transcription_final_path(tmp_path, "X").exists()


def test_an_empty_sheet_is_not_promoted(tmp_path):
    assert finalise_transcriptions(sheet(tmp_path, [])) is None


def test_promotion_drops_the_image_bookkeeping(tmp_path):
    """The image names are for the UI. Leaving them in the finished file
    would put bundle paths into the evaluation's ground truth."""
    path = sheet(tmp_path, [blank(0, text="a", slide_text="a")])
    entry = load_transcriptions(finalise_transcriptions(path))[
        "transcriptions"][0]
    assert "_ocr_input_image" not in entry
    assert "_slide_image" not in entry
    assert entry["text"] == "a"


# --------------------------------------------------------- losing nothing

def test_a_missing_sheet_reads_as_empty_rather_than_raising(tmp_path):
    assert load_transcriptions(tmp_path / "nope.json") == {
        "video_id": "", "transcriptions": []}


def test_a_corrupt_sheet_does_not_take_the_page_down(tmp_path):
    path = tmp_path / "broken.todo.json"
    path.write_text("{not json", encoding="utf-8")
    assert load_transcriptions(path)["transcriptions"] == []


def test_saving_leaves_no_temporary_file_behind(tmp_path):
    """Written through a temporary file so a crash mid-write cannot destroy
    an hour of somebody's typing."""
    path = sheet(tmp_path, [blank(0)])
    save_transcriptions(path, load_transcriptions(path))
    assert not list(tmp_path.glob("*.tmp"))


def test_unicode_survives_a_round_trip(tmp_path):
    """Boards carry mu, theta and degree signs."""
    path = sheet(tmp_path, [blank(0)])
    store = load_transcriptions(path)
    text = "shift = h(1 - 1/μ), θ = 90°"
    put_transcription(store, 0, text, text)
    save_transcriptions(path, store)
    assert load_transcriptions(path)["transcriptions"][0]["text"] == text


# -------------------------------- what the reference writer is shown

def test_the_board_is_offered_beside_the_speech():
    """A reference written from the transcript alone describes only what the
    lecturer said. This project's claim is that the board carries content the
    speech does not, so a speech-only reference marks a board-using
    summariser down for every formula it recovered correctly."""
    from lecturelens.labeling_support import section_board
    section = {"board_items": [
        {"content": "Lens Maker's formula"},
        {"content": "1/f = (mu - 1)(1/R1 - 1/R2)"},
    ]}
    out = section_board(section)
    assert "Lens Maker's formula" in out
    assert "1/f = (mu - 1)(1/R1 - 1/R2)" in out


def test_a_board_item_repeated_across_frames_is_shown_once():
    """A slide left up is captured on board after board."""
    from lecturelens.labeling_support import section_board
    section = {"board_items": [{"content": "Silk Routes"}] * 4}
    assert section_board(section) == "Silk Routes"


def test_a_section_with_no_board_is_not_an_error():
    from lecturelens.labeling_support import section_board
    assert section_board({}) == ""
    assert section_board({"board_items": [{"content": "  "}]}) == ""


def test_the_board_panel_is_capped():
    from lecturelens.labeling_support import section_board
    section = {"board_items": [{"content": "word " * 2000}]}
    assert len(section_board(section)) <= 2500
