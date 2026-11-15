"""Tests for the labelling tool's logic.

Two things here are worth guarding. The queue ordering is the whole reason the
tool exists in this form - it is what turns a fixed hour of labelling into a
balanced set rather than another seventy derivations - and the writes must be
atomic, because there is no Save button and a label is written on every
keystroke.
"""

from __future__ import annotations

import csv
import json

import pytest

from lecturelens.labeling_support import (
    BALANCE_TARGET,
    DISCOURSE_LABELS,
    REGION_LABELS,
    counts_by_label,
    deficits,
    drop_region_label,
    drop_sentence_label,
    load_region_gold,
    load_sentence_labels,
    next_index,
    priority_queue,
    progress_line,
    put_region_label,
    put_sentence_label,
    save_region_gold,
    save_sentence_labels,
)


def region(path, label="printed", board=0, order=0):
    return {"path": path, "label": label, "board": board, "order": order,
            "confidence": 0.9, "area_fraction": 0.2}


# -------------------------------------------------------------- the counting

def test_counts_by_label():
    assert counts_by_label([{"label": "a"}, {"label": "a"}, {"label": "b"}]) \
        == {"a": 2, "b": 1}


def test_a_class_at_the_target_has_no_deficit():
    need = deficits({"printed": BALANCE_TARGET + 5}, ("printed", "equation"))
    assert need["printed"] == 0
    assert need["equation"] == BALANCE_TARGET


def test_a_missing_class_has_the_full_deficit():
    assert deficits({}, ("exam_hint",))["exam_hint"] == BALANCE_TARGET


def test_the_progress_line_puts_the_scarcest_first():
    """So the labeller can see at a glance what is still worth labelling."""
    line = progress_line({"derivation": 74, "exam_hint": 3}, DISCOURSE_LABELS)
    assert line.index("exam_hint") < line.index("derivation")
    assert "derivation 74" in line        # at target, so no "/40" suffix


# --------------------------------------------------------------- the queue

def test_the_scarcest_class_comes_first():
    """The actual situation this was built for: 74 derivations against 3 exam
    hints, where labelling in transcript order would add more derivations."""
    items = [
        {"id": 1, "guess": "derivation"},
        {"id": 2, "guess": "exam_hint"},
        {"id": 3, "guess": "derivation"},
    ]
    counts = {"derivation": 74, "exam_hint": 3}
    queue = priority_queue(items, lambda i: i["guess"], counts,
                           DISCOURSE_LABELS)
    assert queue[0]["id"] == 2


def test_items_of_the_same_class_keep_their_order():
    """Related crops from one board stay together, so the labeller keeps some
    context instead of being thrown around the lecture."""
    items = [{"id": i, "guess": "printed"} for i in range(5)]
    queue = priority_queue(items, lambda i: i["guess"], {}, REGION_LABELS)
    assert [i["id"] for i in queue] == [0, 1, 2, 3, 4]


def test_a_class_already_at_target_stops_jumping_the_queue():
    items = [{"id": 1, "guess": "printed"}, {"id": 2, "guess": "handwriting"}]
    counts = {"printed": BALANCE_TARGET, "handwriting": 0}
    queue = priority_queue(items, lambda i: i["guess"], counts, REGION_LABELS)
    assert queue[0]["id"] == 2


def test_an_item_with_no_suggestion_is_not_promoted():
    """A missing suggestion is not evidence of scarcity, so it should not be
    treated as the rarest thing in the queue."""
    items = [{"id": 1, "guess": None}, {"id": 2, "guess": "exam_hint"}]
    queue = priority_queue(items, lambda i: i["guess"], {}, DISCOURSE_LABELS)
    assert queue[0]["id"] == 2


def test_ordering_can_be_turned_off():
    items = [{"id": 1, "guess": "derivation"}, {"id": 2, "guess": "exam_hint"}]
    queue = priority_queue(items, lambda i: i["guess"], {"derivation": 99},
                           DISCOURSE_LABELS, rare_first=False)
    assert [i["id"] for i in queue] == [1, 2]


def test_the_queue_never_drops_or_duplicates_an_item():
    """Reordering must be a permutation: a dropped crop is one nobody ever
    labels, and a duplicated one is labelled twice."""
    items = [{"id": i, "guess": REGION_LABELS[i % len(REGION_LABELS)]}
             for i in range(40)]
    queue = priority_queue(items, lambda i: i["guess"], {"printed": 10},
                           REGION_LABELS)
    assert sorted(i["id"] for i in queue) == list(range(40))


# ------------------------------------------------------- the region store

def test_a_region_label_round_trips(tmp_path):
    path = tmp_path / "gold.json"
    store = put_region_label({"labels": []}, region("a.png"), "equation", "vid")
    save_region_gold(path, store)
    assert load_region_gold(path)["labels"][0]["label"] == "equation"


def test_relabelling_replaces_rather_than_duplicates(tmp_path):
    store = put_region_label({"labels": []}, region("a.png"), "printed", "vid")
    store = put_region_label(store, region("a.png"), "equation", "vid")
    assert len(store["labels"]) == 1
    assert store["labels"][0]["label"] == "equation"


def test_the_teacher_label_is_kept_alongside_the_human_one():
    """So the two can be compared later without re-running CLIP."""
    store = put_region_label({"labels": []}, region("a.png", label="diagram"),
                             "equation", "vid")
    assert store["labels"][0]["teacher_label"] == "diagram"
    assert store["labels"][0]["label"] == "equation"


def test_undo_removes_the_label(tmp_path):
    store = put_region_label({"labels": []}, region("a.png"), "printed", "vid")
    store = drop_region_label(store, "a.png")
    assert store["labels"] == []


def test_a_corrupt_gold_file_does_not_lose_the_session(tmp_path):
    path = tmp_path / "gold.json"
    path.write_text("{broken", encoding="utf-8")
    assert load_region_gold(path) == {"labels": []}


def test_saving_leaves_no_temporary_file_behind(tmp_path):
    path = tmp_path / "gold.json"
    save_region_gold(path, put_region_label({"labels": []}, region("a.png"),
                                            "printed", "vid"))
    assert list(tmp_path.iterdir()) == [path]


def test_a_write_cannot_leave_a_truncated_file(tmp_path):
    """There is no Save button, so a write happens on every keystroke. A
    partial file would lose the whole session's work, which is why the write
    goes through a temporary file and a rename."""
    path = tmp_path / "gold.json"
    store = {"labels": []}
    for i in range(20):
        store = put_region_label(store, region(f"r{i}.png"), "printed", "vid")
        save_region_gold(path, store)
        json.loads(path.read_text(encoding="utf-8"))     # valid at every step
    assert len(load_region_gold(path)["labels"]) == 20


# ----------------------------------------------------- the sentence store

def test_a_sentence_label_round_trips(tmp_path):
    path = tmp_path / "s.csv"
    rows = put_sentence_label([], "vid", 3, "exam_hint", "this is important")
    save_sentence_labels(path, rows)
    back = load_sentence_labels(path)
    assert back == [{"video_id": "vid", "index": 3, "label": "exam_hint",
                     "text": "this is important"}]


def test_sentence_rows_are_written_in_a_stable_order(tmp_path):
    """So the file's diff shows what was added rather than a reshuffle."""
    path = tmp_path / "s.csv"
    rows = []
    for index in (5, 1, 3):
        rows = put_sentence_label(rows, "vid", index, "example", f"t{index}")
    save_sentence_labels(path, rows)
    assert [r["index"] for r in load_sentence_labels(path)] == [1, 3, 5]


def test_relabelling_a_sentence_replaces_it():
    rows = put_sentence_label([], "vid", 1, "example", "t")
    rows = put_sentence_label(rows, "vid", 1, "definition", "t")
    assert len(rows) == 1 and rows[0]["label"] == "definition"


def test_the_same_index_in_two_lectures_is_two_labels():
    """Sentence indices restart per lecture, so keying on the index alone
    would have one lecture overwrite another's labels."""
    rows = put_sentence_label([], "a", 1, "example", "x")
    rows = put_sentence_label(rows, "b", 1, "definition", "y")
    assert len(rows) == 2


def test_undoing_a_sentence_label_removes_only_that_one():
    rows = put_sentence_label([], "a", 1, "example", "x")
    rows = put_sentence_label(rows, "a", 2, "example", "y")
    rows = drop_sentence_label(rows, "a", 1)
    assert [r["index"] for r in rows] == [2]


def test_a_missing_sentence_file_reads_as_empty(tmp_path):
    assert load_sentence_labels(tmp_path / "nope.csv") == []


def test_rows_without_a_label_are_ignored(tmp_path):
    """A blank label is not a class, and letting one through would train on it."""
    path = tmp_path / "s.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["video_id", "index",
                                                    "label", "text"])
        writer.writeheader()
        writer.writerow({"video_id": "v", "index": 1, "label": "",
                         "text": "x"})
        writer.writerow({"video_id": "v", "index": 2, "label": "example",
                         "text": "y"})
    assert [r["index"] for r in load_sentence_labels(path)] == [2]


def test_text_with_commas_and_quotes_survives(tmp_path):
    """Lecture speech is full of both, and a broken row loses a label."""
    path = tmp_path / "s.csv"
    nasty = 'so, "this" formula, remember it'
    save_sentence_labels(path, put_sentence_label([], "v", 1, "exam_hint", nasty))
    assert load_sentence_labels(path)[0]["text"] == nasty


# ---------------------------------------------------------------- the cursor

def test_the_cursor_finds_the_next_unlabelled_item():
    queue = [{"k": "a"}, {"k": "b"}, {"k": "c"}]
    assert next_index(queue, {"a", "b"}, lambda i: i["k"], start=0) == 2


def test_the_cursor_wraps_to_earlier_unlabelled_items():
    queue = [{"k": "a"}, {"k": "b"}, {"k": "c"}]
    assert next_index(queue, {"b", "c"}, lambda i: i["k"], start=1) == 0


def test_the_cursor_stays_in_range_when_everything_is_labelled():
    queue = [{"k": "a"}, {"k": "b"}]
    assert next_index(queue, {"a", "b"}, lambda i: i["k"], start=1) == 1


def test_the_cursor_handles_an_empty_queue():
    assert next_index([], set(), lambda i: i, start=0) == 0


# ----------------------------------------------------------- the label sets

def test_skip_is_available_for_regions():
    """A marker tray is not printed, handwriting, equation or diagram."""
    assert "skip" in REGION_LABELS


def test_explanation_is_among_the_discourse_labels():
    """The sixth class, beyond the brief's five: most lecture speech is plain
    explanation, and without it that speech is forced into whichever of the
    five fits least badly."""
    assert "explanation" in DISCOURSE_LABELS
    assert len(DISCOURSE_LABELS) == 6


# ------------------------------------------------- two people at once

def test_two_labellers_do_not_overwrite_each_other(tmp_path):
    """The failure that only appears once the tool is shared.

    Each person's page loads the store, then sits on screen for a few seconds
    before they press a key. If the write reuses that loaded copy, it is built
    on a snapshot from before the other person's labels existed and silently
    erases them. Re-reading at write time is what makes the two interleave.
    """
    path = tmp_path / "gold.json"
    save_region_gold(path, {"labels": []})

    # Both pages render and load the store.
    vedant_view = load_region_gold(path)
    anchal_view = load_region_gold(path)

    # Vedant labels first, from his view.
    save_region_gold(path, put_region_label(vedant_view, region("a.png"),
                                            "printed", "vid"))

    # Anchal labels second. Re-reading is the fix; using `anchal_view` here
    # would drop Vedant's label entirely.
    save_region_gold(path, put_region_label(load_region_gold(path),
                                            region("b.png"), "equation", "vid"))

    labels = {e["path"]: e["label"] for e in load_region_gold(path)["labels"]}
    assert labels == {"a.png": "printed", "b.png": "equation"}
    assert anchal_view is not None     # the stale view existed and was not used


def test_the_stale_view_is_what_loses_labels(tmp_path):
    """Pins why the fix is needed, by showing the bug it prevents."""
    path = tmp_path / "gold.json"
    save_region_gold(path, {"labels": []})
    stale = load_region_gold(path)

    save_region_gold(path, put_region_label(load_region_gold(path),
                                            region("a.png"), "printed", "vid"))
    # Writing from the stale view loses a.png - this is the old behaviour.
    save_region_gold(path, put_region_label(stale, region("b.png"),
                                            "equation", "vid"))

    paths = {e["path"] for e in load_region_gold(path)["labels"]}
    assert paths == {"b.png"}, "stale writes drop the other person's label"


def test_two_labellers_interleave_on_sentences(tmp_path):
    path = tmp_path / "s.csv"
    save_sentence_labels(path, [])

    save_sentence_labels(path, put_sentence_label(
        load_sentence_labels(path), "v", 1, "definition", "a"))
    save_sentence_labels(path, put_sentence_label(
        load_sentence_labels(path), "v", 2, "exam_hint", "b"))

    rows = {r["index"]: r["label"] for r in load_sentence_labels(path)}
    assert rows == {1: "definition", 2: "exam_hint"}
