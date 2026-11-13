"""Labelling tool for board crops and transcript sentences.

Two jobs, because both routers need labelled data and the work is the same shape:

- **Boards** - label each extracted board image as printed / handwriting /
  equation / diagram, which trains the MobileNetV3 board router (v2).
- **Sentences** - label each transcript sentence as definition / example /
  derivation / exam hint / off-topic, which trains the discourse router.

Run it with:

    streamlit run app/labeling_app.py

Labels are written to data/labels/ after every click, so the work is never lost
if the browser is closed. A pre-filled suggestion from the current model is
shown and can be accepted with one key, which is much faster than labelling cold
- but suggestions are always visible as suggestions, so the labeller is
correcting rather than rubber-stamping.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lecturelens.config import load_config          # noqa: E402

BOARD_LABELS = ["printed", "handwriting", "equation", "diagram"]
# "none" is here and deliberately not in the router's own label set: real decks
# contain intro cards and outro screens with no lecture content, and a labeller
# needs somewhere to put them rather than being forced into a wrong class.
BOARD_EXTRA = ["none"]
DISCOURSE_LABELS = ["definition", "example", "derivation", "exam_hint", "off_topic"]


def labels_dir() -> Path:
    return load_config().resolve_path("paths.labels")


def cache_dir(video_id: str) -> Path:
    return load_config().resolve_path("paths.cache") / video_id


def available_videos() -> list[str]:
    root = load_config().resolve_path("paths.cache")
    return sorted(p.name for p in root.iterdir() if p.is_dir())


def load_json(path: Path, default):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


# ------------------------------------------------------------------- boards

def board_tab() -> None:
    st.header("Board crops")
    videos = available_videos()
    if not videos:
        st.info("No cached lectures yet. Run the pipeline first.")
        return

    video_id = st.selectbox("Lecture", videos, key="board_video")
    route_path = cache_dir(video_id) / "board_route.json"
    boards_path = cache_dir(video_id) / "board_preprocess.json"
    if not boards_path.exists():
        st.warning(f"No boards for {video_id}. Run --stages keyframes,board_preprocess.")
        return

    boards = load_json(boards_path, {}).get("boards", [])
    routes = {r["index"]: r for r in load_json(route_path, {}).get("routes", [])}

    out_path = labels_dir() / f"board_labels_{video_id}.json"
    store = load_json(out_path, {"video_id": video_id, "labels": []})
    done = {entry["index"]: entry for entry in store["labels"]}

    st.caption(
        f"{len(done)}/{len(boards)} labelled. Saved to {out_path.name} after every "
        "click. 'none' is for frames with no lecture content."
    )
    st.progress(len(done) / max(1, len(boards)))

    unlabelled = [b for b in boards if b["index"] not in done]
    show_all = st.checkbox("Show already-labelled frames too", value=False)
    queue = boards if show_all else unlabelled
    if not queue:
        st.success("Every board in this lecture is labelled.")
        return

    position = st.number_input(
        "Frame", min_value=0, max_value=len(queue) - 1, value=0, step=1
    )
    board = queue[int(position)]
    route = routes.get(board["index"], {})

    left, right = st.columns([3, 1])
    with left:
        st.image(board["path"], use_container_width=True)
    with right:
        st.write(f"**#{board['index']}** at {board['timestamp']:.0f}s")
        if route:
            st.write(f"Model says: **{route['label']}** ({route['confidence']:.0%})")
            st.json(route.get("scores", {}), expanded=False)
        if board.get("person_fraction"):
            st.caption(f"{board['person_fraction']:.0%} of this frame was occluded")

        current = done.get(board["index"], {}).get("label")
        options = BOARD_LABELS + BOARD_EXTRA
        default = options.index(current) if current in options else (
            options.index(route["label"]) if route.get("label") in options else 0
        )
        choice = st.radio("True label", options, index=default, key=f"b{board['index']}")
        mixed = st.checkbox(
            "Also contains another type (mixed slide)",
            value=done.get(board["index"], {}).get("mixed", False),
            key=f"m{board['index']}",
        )

        if st.button("Save", type="primary", key=f"s{board['index']}"):
            store["labels"] = [
                e for e in store["labels"] if e["index"] != board["index"]
            ] + [{
                "index": board["index"],
                "timestamp": board["timestamp"],
                "label": choice,
                "mixed": mixed,
                "content": choice != "none",
                "path": board["path"],
            }]
            store["labels"].sort(key=lambda e: e["index"])
            save_json(out_path, store)
            st.success(f"#{board['index']} = {choice}")
            st.rerun()


# ------------------------------------------------------------ board regions

def region_tab() -> None:
    """Label individual region crops - the gold set for board router v2.

    Separate from the frame tab on purpose. The router now classifies regions,
    not frames, so this is where its training and test labels come from; and
    the two answer different questions, since a frame's dominant class says
    nothing about the formula table in its corner.

    `skip` matters as much as the four classes. A marker tray, a board edge or
    a blank strip is not printed, handwriting, equation or diagram, and forcing
    one of those labels onto it would measure the taxonomy rather than the
    model.
    """
    st.header("Board regions")
    videos = available_videos()
    if not videos:
        st.info("No cached lectures yet. Run the pipeline first.")
        return

    video_id = st.selectbox("Lecture", videos, key="region_video")
    route_path = cache_dir(video_id) / "board_route.json"
    if not route_path.exists():
        st.warning(f"No routed regions for {video_id}. Run --stages board_route.")
        return

    regions = []
    for route in load_json(route_path, {}).get("routes", []):
        for region in route.get("regions", []):
            if region.get("path"):
                regions.append({**region,
                                "board": route["index"],
                                "timestamp": route["timestamp"]})
    if not regions:
        st.warning("This lecture was routed before region segmentation existed.")
        return

    out_path = labels_dir() / "board_regions_gold.json"
    store = load_json(out_path, {"labels": []})
    done = {entry["path"]: entry for entry in store["labels"]}

    st.caption(
        f"{len(done)} crop(s) labelled in total, {len(regions)} in this lecture. "
        f"Saved to {out_path.name} after every click. These are held out of "
        "training entirely, so they are what v1 and v2 are both scored on."
    )

    show_all = st.checkbox("Show already-labelled crops too", value=False,
                           key="region_show_all")
    queue = regions if show_all else [r for r in regions if r["path"] not in done]
    if not queue:
        st.success("Every region in this lecture is labelled.")
        return
    st.progress(1 - len(queue) / max(1, len(regions)))

    position = st.number_input(
        "Crop", min_value=0, max_value=len(queue) - 1, value=0, step=1,
        key="region_position",
    )
    region = queue[int(position)]

    left, right = st.columns([3, 1])
    with left:
        st.image(region["path"], use_container_width=True)
    with right:
        st.write(f"**board {region['board']}**, region {region['order']} "
                 f"at {region['timestamp']:.0f}s")
        st.write(f"Model says: **{region['label']}** ({region['confidence']:.0%})")
        st.json(region.get("scores", {}), expanded=False)
        st.caption(
            f"{region['area_fraction']:.1%} of the board, "
            f"{region.get('lines', 0)} line(s), column {region['column']}"
        )

        options = BOARD_LABELS + ["skip"]
        current = done.get(region["path"], {}).get("label")
        default = options.index(current) if current in options else (
            options.index(region["label"]) if region["label"] in options else 0
        )
        key = f"{region['board']}_{region['order']}"
        choice = st.radio("True label", options, index=default, key=f"rr{key}")

        if st.button("Save", type="primary", key=f"rs{key}"):
            store["labels"] = [
                e for e in store["labels"] if e["path"] != region["path"]
            ] + [{
                "path": region["path"],
                "video_id": video_id,
                "board": region["board"],
                "order": region["order"],
                "label": choice,
                "teacher_label": region["label"],
            }]
            store["labels"].sort(key=lambda e: (e["video_id"], e["board"], e["order"]))
            save_json(out_path, store)
            st.success(f"board {region['board']} r{region['order']} = {choice}")
            st.rerun()


# ---------------------------------------------------------------- sentences

def sentence_tab() -> None:
    st.header("Transcript sentences")
    videos = available_videos()
    if not videos:
        st.info("No cached lectures yet.")
        return

    video_id = st.selectbox("Lecture", videos, key="sentence_video")
    clean_path = cache_dir(video_id) / "clean.json"
    if not clean_path.exists():
        st.warning(f"No cleaned transcript for {video_id}. Run --stages clean.")
        return

    sentences = load_json(clean_path, {}).get("sentences", [])
    route_path = cache_dir(video_id) / "transcript_route.json"
    suggestions = {
        s["index"]: s for s in load_json(route_path, {}).get("sentences", [])
    }

    out_path = labels_dir() / "transcript_sentences.csv"
    import csv

    existing: dict[tuple[str, int], str] = {}
    if out_path.exists():
        with out_path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                existing[(row["video_id"], int(row["index"]))] = row["label"]

    labelled_here = {
        index for (vid, index) in existing if vid == video_id
    }
    st.caption(
        f"{len(labelled_here)}/{len(sentences)} labelled in this lecture, "
        f"{len(existing)} overall. Saved to {out_path.name}."
    )
    st.progress(len(labelled_here) / max(1, len(sentences)))

    only_new = st.checkbox("Hide already-labelled", value=True)
    queue = [
        s for s in sentences
        if not (only_new and s["index"] in labelled_here)
    ]
    if not queue:
        st.success("Every sentence in this lecture is labelled.")
        return

    batch = st.slider("Sentences per screen", 5, 40, 15)
    page = st.number_input(
        "Page", min_value=0, max_value=max(0, (len(queue) - 1) // batch), value=0
    )
    chunk = queue[int(page) * batch : (int(page) + 1) * batch]

    with st.form(f"sentences_{video_id}_{page}"):
        picks: dict[int, str] = {}
        for sentence in chunk:
            suggestion = suggestions.get(sentence["index"], {}).get("label")
            hint = f"  ·  model: {suggestion}" if suggestion else ""
            st.markdown(
                f"**[{sentence['start']:.0f}s]** {sentence['text']}{hint}"
            )
            options = ["(skip)"] + DISCOURSE_LABELS
            default = (
                options.index(suggestion) if suggestion in options else 0
            )
            picks[sentence["index"]] = st.radio(
                f"label_{sentence['index']}", options, index=default,
                horizontal=True, label_visibility="collapsed",
                key=f"r_{video_id}_{sentence['index']}",
            )
            st.divider()

        if st.form_submit_button("Save page", type="primary"):
            for index, label in picks.items():
                if label != "(skip)":
                    existing[(video_id, index)] = label
            rows = []
            text_by_index = {s["index"]: s for s in sentences}
            for (vid, index), label in sorted(existing.items()):
                row = {"video_id": vid, "index": index, "label": label, "text": ""}
                if vid == video_id and index in text_by_index:
                    row["text"] = text_by_index[index]["text"]
                rows.append(row)

            out_path.parent.mkdir(parents=True, exist_ok=True)
            with out_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(
                    handle, fieldnames=["video_id", "index", "label", "text"]
                )
                writer.writeheader()
                writer.writerows(rows)
            st.success(f"Saved. {len(existing)} labelled sentences in total.")
            st.rerun()


def main() -> None:
    st.set_page_config(page_title="LectureLens labelling", layout="wide")
    st.title("LectureLens labelling")
    st.caption(
        "Label board crops for the board router and transcript sentences for the "
        "discourse router. Model suggestions are shown so you correct rather "
        "than start cold."
    )
    boards, regions, sentences = st.tabs(
        ["Board frames", "Board regions", "Transcript sentences"]
    )
    with boards:
        board_tab()
    with regions:
        region_tab()
    with sentences:
        sentence_tab()


if __name__ == "__main__":
    main()
