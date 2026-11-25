"""The logic behind the labelling tool, kept out of the UI so it can be tested.

Labelling is boring, so the tool's job is to make each decision cost one
keystroke and to spend the labeller's patience on the items that will actually
change a number. Two ideas do most of that work.

**One keystroke, no confirm step.** The old tool needed a radio click, a Save
click and a rerun for every crop - three actions per item, and a page number to
nudge between items. Here a label *is* the action: pressing it writes the label
and advances. The cost of removing the confirm step is that a slip is silent,
so there is an undo.

**Rare classes first.** Totals are the obvious thing to maximise and the wrong
one. The discourse labels currently stand at 74 derivation and 3 exam hint: no
classifier learns a class from three examples, and labelling another hundred
sentences in transcript order would mostly add more derivations. So the queue
is ordered by how badly each item's *suggested* class is under-represented,
which turns a fixed hour of labelling into the most balanced set that hour can
buy.

The suggestion comes from the existing model - CLIP for regions, the weak
labeller for sentences - and is always shown as a suggestion, so the labeller
corrects rather than rubber-stamps. It decides the *order*, never the label.
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path

log = logging.getLogger(__name__)

#: The region router's classes, plus `skip`. `skip` matters as much as the
#: four: a marker tray, a board edge or a blank strip is none of them, and
#: forcing a real class onto it would measure the taxonomy, not the model.
REGION_LABELS = ("printed", "handwriting", "equation", "diagram", "skip")

#: The discourse classes. `explanation` is the sixth, added beyond the brief's
#: five because most lecture speech is plain explanation and without it that
#: speech was being forced into whichever of the five fitted least badly.
DISCOURSE_LABELS = ("definition", "example", "derivation", "exam_hint",
                    "explanation", "off_topic")

#: How many of each class is "enough" for ordering purposes. Not a target to
#: hit, just the point past which a class stops being the scarcest thing and
#: should stop jumping the queue.
BALANCE_TARGET = 40


def counts_by_label(entries, key: str = "label") -> dict[str, int]:
    tally: dict[str, int] = {}
    for entry in entries:
        tally[entry[key]] = tally.get(entry[key], 0) + 1
    return tally


def deficits(counts: dict[str, int], labels=REGION_LABELS,
             target: int = BALANCE_TARGET) -> dict[str, int]:
    """How many more of each class would be useful, worst first.

    A class already at or past `target` has a deficit of zero and stops
    pulling items to the front of the queue.
    """
    return {label: max(0, target - counts.get(label, 0)) for label in labels}


def priority_queue(items, suggested_label, counts, labels=REGION_LABELS,
                   target: int = BALANCE_TARGET, rare_first: bool = True):
    """Order unlabelled items so the scarcest classes get labelled first.

    `suggested_label(item)` is the current model's guess. Items whose guess is
    a scarce class come first; within a class the order is left alone, so
    related crops from the same board stay together and the labeller keeps
    some context.

    A guess is not a label - it only decides who gets looked at first. If the
    guesses are wrong the balance will not improve as much, but nothing is
    mislabelled by it.
    """
    if not rare_first:
        return list(items)

    need = deficits(counts, labels, target)
    ordered = sorted(
        enumerate(items),
        key=lambda pair: (-need.get(suggested_label(pair[1]) or "", 0), pair[0]),
    )
    return [item for _, item in ordered]


# ------------------------------------------------------------------ regions

def load_region_gold(path: Path) -> dict:
    if not Path(path).exists():
        return {"labels": []}
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (ValueError, OSError) as exc:
        log.warning("could not read %s: %s", path, exc)
        return {"labels": []}


def save_region_gold(path: Path, store: dict) -> None:
    """Write the whole store every time.

    Appending would be faster and would lose everything on a half-written
    line. These files are a few hundred rows; a full rewrite through a
    temporary file is cheap and cannot leave a truncated file behind.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    store["labels"].sort(key=lambda e: (e.get("video_id", ""), e.get("board", 0),
                                        e.get("order", 0)))
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(store, indent=2, ensure_ascii=False),
                         encoding="utf-8")
    temporary.replace(path)


def put_region_label(store: dict, region: dict, label: str,
                     video_id: str) -> dict:
    """Record one region's label, replacing any earlier one for that crop."""
    store["labels"] = [e for e in store["labels"] if e["path"] != region["path"]]
    store["labels"].append({
        "path": region["path"],
        "video_id": video_id,
        "board": region.get("board", 0),
        "order": region.get("order", 0),
        "label": label,
        "teacher_label": region.get("label"),
    })
    return store


def drop_region_label(store: dict, path: str) -> dict:
    store["labels"] = [e for e in store["labels"] if e["path"] != path]
    return store


# ---------------------------------------------------------------- sentences

SENTENCE_FIELDS = ("video_id", "index", "label", "text")


def load_sentence_labels(path: Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            return [
                {"video_id": row["video_id"], "index": int(row["index"]),
                 "label": row["label"], "text": row.get("text", "")}
                for row in csv.DictReader(handle)
                if row.get("label")
            ]
    except (ValueError, OSError, KeyError) as exc:
        log.warning("could not read %s: %s", path, exc)
        return []


def save_sentence_labels(path: Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = sorted(rows, key=lambda r: (r["video_id"], r["index"]))
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(SENTENCE_FIELDS))
        writer.writeheader()
        writer.writerows([{k: r.get(k, "") for k in SENTENCE_FIELDS}
                          for r in rows])
    temporary.replace(path)


def put_sentence_label(rows: list[dict], video_id: str, index: int,
                       label: str, text: str) -> list[dict]:
    kept = [r for r in rows
            if not (r["video_id"] == video_id and r["index"] == index)]
    kept.append({"video_id": video_id, "index": index, "label": label,
                 "text": text})
    return kept


def drop_sentence_label(rows: list[dict], video_id: str,
                        index: int) -> list[dict]:
    return [r for r in rows
            if not (r["video_id"] == video_id and r["index"] == index)]


# --------------------------------------------------------------- the session

def progress_line(counts: dict[str, int], labels, target: int = BALANCE_TARGET) -> str:
    """A one-line reading of how balanced the set is, scarcest first."""
    need = deficits(counts, labels, target)
    parts = []
    for label in sorted(labels, key=lambda name: -need.get(name, 0)):
        have = counts.get(label, 0)
        parts.append(f"{label} {have}" + ("" if have >= target else f"/{target}"))
    return " · ".join(parts)


def next_index(queue, labelled_keys, key_of, start: int = 0) -> int:
    """The position of the next item that still needs a label.

    Used after a label is written: the queue itself does not change (so the
    view does not jump around), only the cursor moves.
    """
    for position in range(start, len(queue)):
        if key_of(queue[position]) not in labelled_keys:
            return position
    for position in range(0, min(start, len(queue))):
        if key_of(queue[position]) not in labelled_keys:
            return position
    return min(start, max(0, len(queue) - 1))


# -------------------------------------------------- reference notes (Phase 8)

def reference_notes_path(labels_root: Path, video_id: str) -> Path:
    return Path(labels_root) / f"reference_notes_{video_id}.json"


def load_reference_notes(path: Path) -> dict:
    """Human-written notes for one lecture, keyed by section index.

    These are the ground truth ROUGE and BERTScore are measured against, so
    they have to be written by a person. Notes written by the system being
    scored would make the metric measure self-consistency, which is not
    evidence of anything.
    """
    path = Path(path)
    if not path.exists():
        return {"video_id": path.stem.replace("reference_notes_", ""),
                "sections": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        data.setdefault("sections", {})
        return data
    except (ValueError, OSError) as exc:
        log.warning("could not read %s: %s", path, exc)
        return {"video_id": "", "sections": {}}


def save_reference_notes(path: Path, store: dict) -> None:
    """Write through a temporary file, as with the labels."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(store, indent=2, ensure_ascii=False),
                         encoding="utf-8")
    temporary.replace(path)


def put_reference_note(store: dict, index: int, text: str) -> dict:
    """Record one section's note; an empty note removes it.

    Removing rather than storing "" matters: a blank reference would be
    scored as a reference the writer meant to be empty, dragging ROUGE down
    for a section nobody got to.
    """
    text = (text or "").strip()
    if text:
        store["sections"][str(index)] = text
    else:
        store["sections"].pop(str(index), None)
    return store


def section_transcript(section: dict, max_chars: int = 4000) -> str:
    """The spoken text of a section, for the writer to work from."""
    parts = [s.get("text", "") for s in section.get("sentences", [])]
    text = " ".join(p for p in parts if p).strip()
    return text[:max_chars]


def section_board(section: dict, max_chars: int = 2500) -> str:
    """What was written on the board during a section, for the writer.

    Reference notes written from the transcript alone describe only what the
    lecturer *said*, and this project's central claim is that the board
    carries content the speech does not. Scoring a board-using summariser
    against a speech-only reference marks it down for every formula and
    definition it recovered correctly, so the measured benefit of the board
    comes out lower than it is.

    The items come from `fuse.json`, which carries board content and has no
    `summary` field at all - so a writer shown this cannot be shown the
    generated notes by accident, however this function is later called.
    """
    seen, lines = set(), []
    for item in section.get("board_items") or []:
        content = str(item.get("content") or "").strip()
        if not content or content in seen:
            continue
        seen.add(content)
        lines.append(content)
    return "\n\n".join(lines)[:max_chars]


def notes_progress(store: dict, sections: list) -> tuple[int, int]:
    done = sum(1 for s in sections if str(s["index"]) in store.get("sections", {}))
    return done, len(sections)


# --------------------------------------------------- board transcriptions

#: Where `scripts/make_transcription_bundle.py` leaves its skeletons, and
#: where a finished one is promoted to. The `.todo` suffix is what keeps a
#: half-finished sheet out of the evaluation: `evaluate_ocr` reads
#: `board_text_<id>.json` and nothing else, so a sheet in progress cannot
#: quietly contribute blank references to a CER number.
def transcription_todo_path(labels_root: Path, video_id: str) -> Path:
    return Path(labels_root) / f"board_text_{video_id}.todo.json"


def transcription_final_path(labels_root: Path, video_id: str) -> Path:
    return Path(labels_root) / f"board_text_{video_id}.json"


def load_transcriptions(path: Path) -> dict:
    """A transcription sheet, finished or in progress."""
    path = Path(path)
    if not path.exists():
        return {"video_id": "", "transcriptions": []}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        data.setdefault("transcriptions", [])
        return data
    except (ValueError, OSError) as exc:
        log.warning("could not read %s: %s", path, exc)
        return {"video_id": "", "transcriptions": []}


def save_transcriptions(path: Path, store: dict) -> None:
    """Write through a temporary file, as with the labels.

    There is no Save button in the UI - typing into a box and moving on is
    the action - so a crash mid-write must not be able to destroy an hour of
    somebody's typing.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(store, indent=1, ensure_ascii=False),
                         encoding="utf-8")
    temporary.replace(path)


def put_transcription(store: dict, index: int, text: str, slide_text: str,
                      partial: bool = False, note: str = "") -> dict:
    """Record one board's two readings.

    `slide_text` is stored even when it equals `text`, which is most of the
    time - on a clean slide nothing is hidden and the two are the same
    sentence typed twice. Storing it anyway is what lets the evaluation tell
    "the annotator checked and they match" from "the annotator has not done
    this board", and those mean opposite things for a CER number.
    """
    for entry in store.get("transcriptions", []):
        if int(entry.get("index", -1)) == int(index):
            entry["text"] = (text or "").strip()
            entry["slide_text"] = (slide_text or "").strip()
            entry["partial"] = bool(partial)
            entry["note"] = (note or "").strip()
            break
    return store


def transcription_done(entry: dict) -> bool:
    """A board counts as done when both readings are present."""
    return bool(str(entry.get("text") or "").strip()
                and str(entry.get("slide_text") or "").strip())


def transcription_progress(store: dict) -> tuple[int, int]:
    entries = store.get("transcriptions", [])
    return sum(1 for e in entries if transcription_done(e)), len(entries)


def finalise_transcriptions(todo_path: Path) -> Path | None:
    """Promote a finished sheet to the name the evaluation reads.

    -> the new path, or None when boards are still blank. Deliberately all
    or nothing: a sheet half-promoted would put empty references into CER,
    where an empty reference scores a perfect hypothesis as 100% error.
    """
    todo_path = Path(todo_path)
    store = load_transcriptions(todo_path)
    done, total = transcription_progress(store)
    if not total or done < total:
        return None

    for entry in store.get("transcriptions", []):
        for key in ("_ocr_input_image", "_slide_image"):
            entry.pop(key, None)

    final = todo_path.with_name(todo_path.name.replace(".todo.json", ".json"))
    save_transcriptions(final, store)
    return final
