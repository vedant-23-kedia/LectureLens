"""Fast labelling for the board router and the discourse router.

    streamlit run app/labeling_app.py

One keystroke per item. Press `1`-`5` (regions) or `1`-`6` (sentences) and the
label is written and the next item appears. `0` skips, `u` undoes the last one.
The mouse works too - the number keys are drawn on the buttons.

The decisions live in lecturelens/labeling_support.py and are tested; this file
is the UI. Two things about it are worth knowing before using it.

**There is no Save button.** A label *is* the action: pressing it writes to
disk immediately, through a temporary file, so closing the browser loses
nothing and a crash cannot leave a half-written label file. The cost of
dropping the confirm step is that a slip is silent, which is what `u` is for.

**The queue is ordered by scarcity, not by time.** The discourse labels
currently stand at 74 derivation against 3 exam hint, and no classifier learns
a class from three examples. Labelling in transcript order would mostly add
more derivations, so items whose *suggested* class is scarce come first. The
suggestion decides the order only - never the label - and is always shown as a
suggestion so you correct rather than rubber-stamp.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lecturelens.config import load_config                      # noqa: E402
from lecturelens.labeling_support import (                      # noqa: E402
    BALANCE_TARGET,
    DISCOURSE_LABELS,
    REGION_LABELS,
    counts_by_label,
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

st.set_page_config(page_title="LectureLens labelling", layout="wide")


@st.cache_resource
def _config():
    return load_config()


def labels_dir() -> Path:
    return _config().resolve_path("paths.labels")


def cache_root() -> Path:
    return _config().resolve_path("paths.cache")


def load_json(path: Path, default):
    if not Path(path).exists():
        return default
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return default


def keyboard(count: int) -> None:
    """Let the number keys press the label buttons.

    Streamlit has no keyboard API, so this listens in the component's iframe
    and clicks the matching button in the parent page. It is the one piece of
    this tool that depends on how Streamlit happens to render, so it is written
    to fail quietly: if the parent document cannot be reached, the buttons
    still work with the mouse and nothing breaks.
    """
    st.components.v1.html(
        """
<script>
const doc = window.parent && window.parent.document;
if (doc && !doc.__lensKeys) {
  doc.__lensKeys = true;
  doc.addEventListener('keydown', (event) => {
    if (event.metaKey || event.ctrlKey || event.altKey) return;
    const tag = (doc.activeElement && doc.activeElement.tagName) || '';
    if (tag === 'INPUT' || tag === 'TEXTAREA') return;
    const buttons = Array.from(doc.querySelectorAll('button'));
    const find = (prefix) => buttons.find(
      (b) => (b.innerText || '').trim().toLowerCase().startsWith(prefix));
    let target = null;
    if (/^[0-9]$/.test(event.key)) target = find(event.key + ' ');
    else if (event.key.toLowerCase() === 'u') target = find('u ');
    if (target) { event.preventDefault(); target.click(); }
  });
}
</script>
        """,
        height=0,
    )


def label_buttons(labels, on_pick, prefix: str, stacked: bool = False,
                  highlight: str | None = None) -> None:
    """One button per label, numbered from 1.

    The number is the button's position, and the keyboard handler finds the
    button by the digit its text starts with - so the two cannot drift apart
    the way a separate key-to-label mapping would.

    `stacked` puts them in a column beside the item instead of in a row below
    it. Board crops are tall enough to push a row of buttons off the screen,
    and a scroll on every crop would undo most of what one-key labelling buys.

    `highlight` colours the model's suggested label rather than the first one.
    Colouring button 1 would read as "this is the recommended answer" when it
    is only the first in the list, which invites a wrong keystroke on every
    item the model got right.
    """
    containers = ([st.container() for _ in labels] if stacked
                  else st.columns(len(labels)))
    for position, (box, label) in enumerate(zip(containers, labels), start=1):
        with box:
            if st.button(f"{position} {label}", key=f"{prefix}_{label}",
                         use_container_width=True,
                         type="primary" if label == highlight else "secondary"):
                on_pick(label)


# ------------------------------------------------------------ board regions

def region_tab() -> None:
    st.subheader("Board regions")
    st.caption(
        "The gold set the board router is scored on. These are held out of "
        "training, so v1 (CLIP) and v2 (MobileNetV3) are both measured against "
        "them. `skip` is for a marker tray, a board edge or a blank strip - "
        "forcing a real class onto those would measure the taxonomy, not the "
        "model."
    )

    lectures = sorted(
        p.name for p in cache_root().iterdir()
        if p.is_dir() and (p / "board_route.json").exists()
    )
    if not lectures:
        st.info("No routed lectures yet. Run --stages board_route.")
        return

    gold_path = labels_dir() / "board_regions_gold.json"
    store = load_region_gold(gold_path)
    done = {entry["path"] for entry in store["labels"]}

    chosen = st.multiselect("Lectures", lectures, default=lectures,
                            key="region_lectures")
    regions = []
    for video_id in chosen:
        routes = load_json(cache_root() / video_id / "board_route.json", {})
        for route in routes.get("routes", []):
            for region in route.get("regions", []):
                if region.get("path"):
                    regions.append({**region, "board": route["index"],
                                    "timestamp": route["timestamp"],
                                    "video_id": video_id})
    if not regions:
        st.warning("These lectures were routed before region segmentation existed.")
        return

    # Count only labels for crops that still exist. The gold file also holds
    # entries from an earlier run of region segmentation, where the crops were
    # cut differently and the file names no longer match. Those are harmless -
    # the trainer joins on path, so they never match anything - but counting
    # them produced "355 of 295 crops labelled", and a progress line that
    # reads as more-than-everything is worse than no progress line.
    here = {r["path"] for r in regions}
    labelled_here = [e for e in store["labels"] if e["path"] in here]
    counts = counts_by_label(labelled_here)
    stale = len(store["labels"]) - len(labelled_here)

    st.progress(min(1.0, len(labelled_here) / max(1, len(regions))))
    st.caption(f"**{len(labelled_here)} of {len(regions)} crops labelled.**  "
               f"{progress_line(counts, REGION_LABELS, BALANCE_TARGET)}")
    if stale:
        st.caption(f"({stale} older labels in the file are from a previous "
                   f"segmentation and are ignored.)")

    rare_first = st.checkbox(
        "Scarcest classes first", value=True, key="region_rare",
        help="Orders the queue by how under-represented each crop's suggested "
             "class is, so a fixed hour buys the most balanced set. The "
             "suggestion never sets the label.",
    )
    pending = [r for r in regions if r["path"] not in done]
    if not pending:
        st.success(f"Every crop in these lectures is labelled - {len(done)} in total.")
        return

    queue = priority_queue(pending, lambda r: r.get("label"), counts,
                           REGION_LABELS, BALANCE_TARGET, rare_first)
    cursor = min(st.session_state.get("region_cursor", 0), len(queue) - 1)
    region = queue[cursor]

    def pick(label: str) -> None:
        # Re-read immediately before writing, rather than reusing the copy
        # loaded when the page rendered. Two people labelling at once each sit
        # on a page for several seconds before clicking, and a write built on
        # that stale snapshot silently erases every label the other person
        # made in between. Reading here shrinks the window to the microseconds
        # between the read and the atomic rename.
        fresh = load_region_gold(gold_path)
        save_region_gold(gold_path,
                         put_region_label(fresh, region, label,
                                          region["video_id"]))
        st.session_state["region_last"] = region["path"]
        st.session_state["region_cursor"] = 0     # the queue reorders; restart
        st.rerun()

    # The buttons sit beside the crop rather than under it. Board crops are
    # tall - a full board is most of a screen - and a row of buttons below one
    # lands off the fold, costing a scroll on every single crop. Side by side,
    # the image, the suggestion and every label stay on one screen.
    left, right = st.columns([3, 1])
    with left:
        st.image(region["path"], use_container_width=True)
    with right:
        st.markdown(f"Model suggests  \n**{region.get('label', '?')}** "
                    f"({region.get('confidence', 0):.0%})")
        label_buttons(REGION_LABELS, pick, "rbtn", stacked=True,
                      highlight=region.get("label"))

        last = st.session_state.get("region_last")
        if last and st.button("u  undo", key="region_undo",
                              use_container_width=True):
            save_region_gold(gold_path,
                             drop_region_label(load_region_gold(gold_path), last))
            st.session_state["region_last"] = None
            st.rerun()

        st.caption(f"{region['video_id']} · board {region['board']} · "
                   f"region {region['order']} · {region['timestamp']:.0f}s  \n"
                   f"{region.get('area_fraction', 0):.1%} of the board · "
                   f"{region.get('lines', 0)} line(s)  \n"
                   f"**{len(queue)} left**")

    keyboard(len(REGION_LABELS))


# ---------------------------------------------------------------- sentences

def sentence_tab() -> None:
    st.subheader("Transcript sentences")
    st.caption(
        "The discourse router's training and test data. Exam hints and "
        "definitions are the scarce classes and the ones the notes actually "
        "use, so they are worth more than another derivation."
    )

    lectures = sorted(
        p.name for p in cache_root().iterdir()
        if p.is_dir() and (p / "clean.json").exists()
    )
    if not lectures:
        st.info("No cleaned transcripts yet. Run --stages clean.")
        return

    out_path = labels_dir() / "transcript_sentences.csv"
    rows = load_sentence_labels(out_path)
    counts = counts_by_label(rows)

    chosen = st.multiselect("Lectures", lectures,
                            default=lectures[:1], key="sentence_lectures")
    sentences, suggestions = [], {}
    for video_id in chosen:
        clean = load_json(cache_root() / video_id / "clean.json", {})
        for sentence in clean.get("sentences", []):
            sentences.append({**sentence, "video_id": video_id})
        routed = load_json(cache_root() / video_id / "transcript_route.json", {})
        for item in routed.get("sentences", []):
            suggestions[(video_id, item["index"])] = item.get("label")
    if not sentences:
        st.warning("No sentences in the chosen lectures.")
        return

    done = {(r["video_id"], r["index"]) for r in rows}
    here = sum(1 for s in sentences if (s["video_id"], s["index"]) in done)
    st.progress(min(1.0, here / max(1, len(sentences))))
    st.caption(f"**{here} of {len(sentences)} labelled here, {len(rows)} overall.**  "
               f"{progress_line(counts, DISCOURSE_LABELS, BALANCE_TARGET)}")

    rare_first = st.checkbox("Scarcest classes first", value=True,
                             key="sentence_rare")
    pending = [s for s in sentences
               if (s["video_id"], s["index"]) not in done]
    if not pending:
        st.success("Every sentence in these lectures is labelled.")
        return

    queue = priority_queue(
        pending, lambda s: suggestions.get((s["video_id"], s["index"])),
        counts, DISCOURSE_LABELS, BALANCE_TARGET, rare_first,
    )
    cursor = min(st.session_state.get("sentence_cursor", 0), len(queue) - 1)
    sentence = queue[cursor]
    suggestion = suggestions.get((sentence["video_id"], sentence["index"]))

    def pick(label: str) -> None:
        # Re-read before writing - see the note in the region tab. Two people
        # labelling at once would otherwise overwrite each other's rows.
        save_sentence_labels(out_path, put_sentence_label(
            load_sentence_labels(out_path), sentence["video_id"],
            sentence["index"], label, sentence["text"]))
        st.session_state["sentence_last"] = (sentence["video_id"],
                                             sentence["index"])
        st.session_state["sentence_cursor"] = 0
        st.rerun()

    # A little context either side: whether a sentence is a definition or an
    # aside often only reads from what came before it.
    index_in_lecture = {(s["video_id"], s["index"]): i
                        for i, s in enumerate(sentences)}
    position = index_in_lecture[(sentence["video_id"], sentence["index"])]
    for neighbour in sentences[max(0, position - 2):position]:
        st.caption(f"…{neighbour['text']}")

    st.markdown(f"### {sentence['text']}")
    st.caption(
        f"{sentence['video_id']} · sentence {sentence['index']} · "
        f"{sentence['start']:.0f}s · "
        + (f"model suggests **{suggestion}**" if suggestion
           else "no model suggestion")
        + f" · {len(queue)} left"
    )
    for neighbour in sentences[position + 1:position + 3]:
        st.caption(f"{neighbour['text']}…")

    label_buttons(DISCOURSE_LABELS, pick, "sbtn", highlight=suggestion)
    keyboard(len(DISCOURSE_LABELS))

    last = st.session_state.get("sentence_last")
    if last and st.button("u  undo", key="sentence_undo"):
        save_sentence_labels(
            out_path, drop_sentence_label(load_sentence_labels(out_path), *last))
        st.session_state["sentence_last"] = None
        st.rerun()


# ------------------------------------------------------------- board frames

def frame_tab() -> None:
    """Whole-frame labels.

    Kept because the frame labels already collected are real data, but the
    router classifies *regions* now, so this is no longer where its accuracy
    comes from - a frame's dominant class says nothing about the formula table
    in its corner.
    """
    st.subheader("Board frames (whole-frame labels) — read only")
    st.info(
        "**Nothing to do here.** This tab shows whole-frame labels collected "
        "before the router moved to regions. It has no labelling controls on "
        "purpose: a frame's single label says nothing about the formula table "
        "in its corner, and **no model reads these labels** — the board router "
        "trains on `board_regions.csv` and `board_regions_gold.json`, which "
        "come from the **Board regions** tab.\n\n"
        "Labelling here would produce data nothing consumes."
    )

    lectures = sorted(
        p.name for p in cache_root().iterdir()
        if p.is_dir() and (p / "board_preprocess.json").exists()
    )
    if not lectures:
        st.info("No preprocessed lectures yet.")
        return
    video_id = st.selectbox("Lecture", lectures, key="frame_video")
    boards = load_json(cache_root() / video_id / "board_preprocess.json",
                       {}).get("boards", [])
    out_path = labels_dir() / f"board_labels_{video_id}.json"
    store = load_json(out_path, {"video_id": video_id, "labels": []})
    st.caption(f"{len(store['labels'])} of {len(boards)} frames labelled "
               f"in {out_path.name}.")


# -------------------------------------------------- reference notes (Phase 8)

def notes_tab() -> None:
    """Write the human notes ROUGE and BERTScore are measured against.

    One section at a time, with that section's transcript beside the box, so
    the job is reading and condensing rather than writing from a blank page.

    The system's own summary is deliberately **not** shown. Seeing it first
    would anchor whatever gets written, and a reference anchored to the output
    being scored measures agreement with itself rather than quality.
    """
    from lecturelens.labeling_support import (
        load_reference_notes,
        notes_progress,
        put_reference_note,
        reference_notes_path,
        save_reference_notes,
        section_board,
        section_transcript,
    )

    st.subheader("Reference notes")
    st.caption(
        "Ground truth for the summary evaluation. Write what the lecturer "
        "actually taught in this section, in your own words - two to five "
        "sentences, the way you would write revision notes. "
        "**Do not read the generated notes first**: a reference written after "
        "seeing the output measures agreement with that output, not quality."
    )

    lectures = sorted(
        p.name for p in cache_root().iterdir()
        if p.is_dir() and (p / "segment.json").exists()
    )
    if not lectures:
        st.info("No segmented lectures yet. Run --stages segment.")
        return

    video_id = st.selectbox("Lecture", lectures, key="notes_video")
    segment = load_json(cache_root() / video_id / "segment.json", {})
    sections = segment.get("sections", [])
    if not sections:
        st.warning("That lecture has no sections.")
        return

    path = reference_notes_path(labels_dir(), video_id)
    store = load_reference_notes(path)
    done, total = notes_progress(store, sections)
    st.progress(done / max(1, total))
    st.caption(f"**{done} of {total} sections written** for {video_id} "
               f"-> {path.name}")

    def section_title(s: dict) -> str:
        mark = "done" if str(s["index"]) in store["sections"] else "    "
        start = int(s["start"])
        name = s.get("title") or f"Section {s['index'] + 1}"
        return f"[{mark}] {start // 60}:{start % 60:02d}  {name}"

    titles = [section_title(s) for s in sections]
    choice = st.selectbox("Section", range(len(sections)),
                          format_func=lambda i: titles[i], key="notes_section")
    section = sections[choice]

    # The board beside the speech. A reference written from the transcript
    # alone describes only what the lecturer *said*, and the claim this
    # project makes is that the board carries content the speech does not -
    # so a speech-only reference marks a board-using summariser down for
    # every formula it recovered correctly. Board items come from
    # `fuse.json`, which has no `summary` field at all, so this panel cannot
    # show the generated notes by accident.
    fused = load_json(cache_root() / video_id / "fuse.json", {})
    fused_section = next(
        (s for s in fused.get("sections", [])
         if s.get("index") == section["index"]), {})
    board = section_board(fused_section)

    left, right = st.columns([1, 1])
    with left:
        st.markdown("**What was said** (the transcript for this section)")
        st.text_area("transcript", section_transcript(section), height=250,
                     disabled=True, label_visibility="collapsed",
                     key=f"tr_{video_id}_{section['index']}")
        st.markdown("**What was on the board** (read by OCR, so expect errors)")
        st.text_area("board", board or "(nothing read from the board here)",
                     height=160, disabled=True, label_visibility="collapsed",
                     key=f"bd_{video_id}_{section['index']}")
    with right:
        st.markdown("**Your notes for this section**")
        text = st.text_area(
            "notes", store["sections"].get(str(section["index"]), ""),
            height=430, label_visibility="collapsed",
            placeholder="What did the lecturer actually teach here?",
            key=f"nt_{video_id}_{section['index']}",
        )
        save, skip = st.columns(2)
        if save.button("Save section", type="primary", use_container_width=True):
            save_reference_notes(
                path, put_reference_note(store, section["index"], text))
            st.success("saved")
            st.rerun()
        if skip.button("Next section", use_container_width=True):
            st.session_state["notes_section"] = min(choice + 1,
                                                    len(sections) - 1)
            st.rerun()


def main() -> None:
    st.title("LectureLens labelling")
    st.caption(
        "One keystroke per item: press the number on the button, and the next "
        "item appears. `u` undoes the last one. Everything is written to disk "
        "immediately, so closing the tab loses nothing."
    )
    # The frame tab is superseded and needs whole-board images, which the
    # teammate bundle deliberately leaves behind - it ships region crops only,
    # which is what makes it 40 MB rather than 200. Showing the tab there put
    # "No preprocessed lectures yet" in front of someone who had done nothing
    # wrong, so it only appears when it has something to show.
    has_frames = any(
        (p / "board_preprocess.json").exists()
        for p in cache_root().iterdir() if p.is_dir()
    )
    names = ["Board regions", "Transcript sentences", "Reference notes"]
    if has_frames:
        names.append("Board frames")

    tabs = st.tabs(names)
    with tabs[0]:
        region_tab()
    with tabs[1]:
        sentence_tab()
    with tabs[2]:
        notes_tab()
    if has_frames:
        with tabs[3]:
            frame_tab()


if __name__ == "__main__":
    main()
