"""LectureLens in the browser.

    streamlit run app/streamlit_app.py

Paste a lecture link, wait, read the notes.

This file is the UI and the decisions live in `lecturelens/app_support.py`,
where they are tested. What is here is almost entirely a question of what a
person is told, and the answer this version settled on is: as little about
the machine as possible.

The earlier version offered a **Summariser** dropdown with `textrank` and
`bart` in it, a **Device** dropdown with `cuda`, and a progress bar reading
`Phase 3 · ocr_correct — Fix OCR with transcript-guided vocabulary`. Every
one of those is true, and none of it belongs in front of somebody who wants
notes from a lecture. The pipeline's fourteen stages are shown as the four
things it is actually doing, the choices are behind an **Advanced** panel
with sensible defaults, and the raw OCR dump is gone from the main view -
what survived it is in the notes, and what did not is a developer's concern.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lecturelens import pipeline                                  # noqa: E402
from lecturelens.app_support import (                             # noqa: E402
    chapter_rows,
    display_title,
    friendly_step,
    headline_numbers,
    lecture_headline,
    load_artefact,
    pipeline_story,
    plan_stages,
    processed_lectures,
    run_stages,
    step_number,
    strip_document_header,
    strip_html_tags,
    study_blocks,
)
from lecturelens.cache import Cache, video_id_for                  # noqa: E402
from lecturelens.config import load_config, load_env, resolve_device  # noqa: E402
from lecturelens.schema import format_timestamp                    # noqa: E402

st.set_page_config(page_title="LectureLens", page_icon="📖",
                   layout="centered")

# Centred and narrow, not `layout="wide"`. The thing on screen is a document
# to read, and a line of prose stretched across a desktop monitor is harder
# to read than the same line in a column.
st.markdown("""
<style>
  .block-container { padding-top: 2.2rem; max-width: 46rem; }
  h1 { letter-spacing: -0.02em; }
  .stButton button { border-radius: 8px; font-weight: 600; }
  div[data-testid="stMetricValue"] { font-size: 1.5rem; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def _config():
    load_env()
    return load_config()


# ----------------------------------------------------------------- running

def run_with_progress(ctx):
    """Execute the pipeline, saying what it is doing in plain words."""
    stages = plan_stages(pipeline.STAGES)
    bar = st.progress(0.0, text="Getting started")
    note = st.empty()

    def report(progress):
        if progress.name == "done":
            bar.progress(1.0, text="Done")
            note.empty()
            return
        step, total = step_number(progress.name)
        bar.progress(progress.fraction,
                     text=f"Step {step} of {total} — {friendly_step(progress.name)}")

    with st.spinner("A new lecture takes a few minutes. "
                    "Opening it again later is instant."):
        outcome = run_stages(ctx, stages, on_progress=report)

    if outcome["failures"]:
        with st.expander("Some parts did not finish — the rest is below"):
            for name, why in outcome["failures"].items():
                st.write(f"**{name}** — {why}")
    return outcome


def build_context(config, source: str, device: str, summariser: str):
    config.data.setdefault("notes", {})["summarizer"] = summariser
    cache = Cache(root=config.resolve_path("paths.cache"),
                  video_id=video_id_for(source), enabled=True)
    return pipeline.PipelineContext(
        source=source, config=config, cache=cache,
        device=resolve_device(device), results={}, output_dir=None,
    )


# ------------------------------------------------------------- the results

def view_notes(cache_dir: Path):
    pdf = cache_dir / "notes.pdf"
    notes_md = cache_dir / "notes.md"
    if not notes_md.exists():
        st.info("The notes for this lecture have not been written yet.")
        return

    if pdf.exists():
        st.download_button("Download as PDF", pdf.read_bytes(),
                           file_name="notes.pdf", mime="application/pdf",
                           type="primary", use_container_width=True)

    st.divider()
    # Without `strip_document_header` the exported title block renders under
    # the one the app has already drawn, and its contents list becomes four
    # anchor links that lead nowhere in Streamlit.
    body = strip_html_tags(
        strip_document_header(notes_md.read_text(encoding="utf-8")))
    for kind, payload, caption in study_blocks(body, cache_dir):
        if kind == "image":
            if Path(payload).exists():
                st.image(payload, caption=caption or None,
                         use_container_width=True)
        else:
            st.markdown(payload)


def view_pictures(cache_dir: Path):
    """Every picture the notes kept, on one page."""
    notes_md = cache_dir / "notes.md"
    if not notes_md.exists():
        st.info("Nothing here yet.")
        return
    images = [(p, c) for kind, p, c in study_blocks(
        strip_html_tags(strip_document_header(
            notes_md.read_text(encoding="utf-8"))), cache_dir)
        if kind == "image" and Path(p).exists()]
    if not images:
        st.info("This lecture had no diagrams worth keeping — "
                "a talk with nothing drawn on the board.")
        return
    st.caption(f"{len(images)} picture(s) taken from the board.")
    for path, caption in images:
        st.image(path, caption=caption or None, use_container_width=True)


def view_behind(cache_dir: Path):
    """The multimodal claim, made visible on one section.

    Everywhere else the app hides the machine, because somebody who wants
    notes does not care which model read the board. In a viva they care
    about nothing else, and "speech and board together beat either alone" is
    invisible in a finished page of notes.
    """
    segment = load_artefact(cache_dir, "segment")
    if not segment:
        st.info("Nothing here yet.")
        return

    sections = segment.get("sections", [])

    def label_for(section: dict) -> str:
        name = section.get("title") or f"Part {section['index'] + 1}"
        return f"{format_timestamp(section['start'])} · {name}"

    labels = [label_for(s) for s in sections]
    chosen = st.selectbox("Pick a part of the lecture", range(len(sections)),
                          format_func=lambda i: labels[i])
    story = pipeline_story(cache_dir, sections[chosen]["index"])

    said, written = st.columns(2)
    with said:
        st.markdown("##### 1 · What the lecturer said")
        st.caption("Transcribed, then each sentence tagged by the discourse "
                   "router.")
        for line in story["spoken"][:6]:
            tag = f"`{line['label']}`" if line["label"] else ""
            st.markdown(f"{tag} {line['text']}")
        if len(story["spoken"]) > 6:
            st.caption(f"...and {len(story['spoken']) - 6} more sentences.")

    with written:
        st.markdown("##### 2 · What was on the board")
        st.caption("Found by frame comparison, routed to an OCR expert, read.")
        if not story["board"]:
            st.caption("_Nothing was written during this part._")
        for item in story["board"][:3]:
            image = Path(item["image"])
            if image.is_file():
                st.image(str(image), use_container_width=True)
            st.markdown(f"`{item['label']}` · trust *{item['trust'] or 'n/a'}*")
            st.code(item["content"][:300], language=None)

    st.divider()
    fixed, result = st.columns(2)
    with fixed:
        st.markdown("##### 3 · What the speech repaired in the reading")
        st.caption("OCR misreads shapes; the lecturer said the same words "
                   "aloud seconds earlier.")
        if story["corrections"]:
            for fix in story["corrections"]:
                where = fix["source"].replace("_", " ")
                st.markdown(f"**{fix['original']}** → **{fix['corrected']}**")
                st.caption(f"matched a word from the {where}, "
                           f"{fix['score']:.0f}% similar")
        else:
            st.caption("_The reading needed no repair here._")

    with result:
        st.markdown("##### 4 · The note the two produced")
        st.caption("Written from both records at once, not from either alone.")
        st.success(story["note"] or "_No note for this part._")


def view_chapters(cache_dir: Path, video_id: str):
    segment = load_artefact(cache_dir, "segment")
    if not segment:
        st.info("Nothing here yet.")
        return
    rows = chapter_rows(segment, load_artefact(cache_dir, "notes"), video_id)
    st.caption("Each row links back to that moment in the video.")
    st.dataframe(rows, use_container_width=True, hide_index=True)


def show(config, video_id: str):
    cache_dir = Path(config.resolve_path("paths.cache")) / video_id
    metadata = load_artefact(cache_dir, "metadata") or {}

    st.title(display_title(metadata.get("title", ""), video_id))
    line = [metadata.get("channel") or metadata.get("uploader")]
    head = lecture_headline(cache_dir)
    if head["topics"]:
        line.append(f"{head['topics']} topics")
        line.append(f"about {head['minutes_to_read']} min to read")
    st.caption(" · ".join(p for p in line if p))

    notes, pictures, chapters, behind = st.tabs(
        ["Your notes", "Pictures", "Jump to a part", "How it was made"])
    with notes:
        view_notes(cache_dir)
    with pictures:
        view_pictures(cache_dir)
    with chapters:
        view_chapters(cache_dir, video_id)
    with behind:
        view_behind(cache_dir)

    st.divider()
    if st.button("← Back to all lectures"):
        st.session_state.pop("video_id", None)
        st.rerun()


# ------------------------------------------------------------- the landing

def landing(config) -> dict:
    st.title("LectureLens")
    st.markdown(
        "Turn a lecture video into study notes — using both what the "
        "lecturer **says** and what they **write on the board**."
    )

    url = st.text_input("Paste a YouTube link",
                        placeholder="https://youtu.be/...")
    upload = st.file_uploader(
        "or upload a video or audio file",
        type=["mp4", "mkv", "mp3", "wav", "vtt", "srt", "txt"])

    with st.expander("Advanced"):
        st.caption("The defaults are the right answer unless you are "
                   "testing something.")
        summariser = st.selectbox(
            "How the notes get written",
            ["bart", "textrank"],
            format_func=lambda v: {
                "bart": "Rewrite in clear prose (default)",
                "textrank": "Only reuse the lecturer's own sentences",
            }[v])
        device = st.selectbox(
            "Run on", ["auto", "cpu", "cuda"],
            format_func=lambda v: {"auto": "Whatever is fastest (default)",
                                   "cpu": "Processor only",
                                   "cuda": "Graphics card"}[v])

    go = st.button("Make my notes", type="primary",
                   use_container_width=True, disabled=not (url or upload))

    done = processed_lectures(config.resolve_path("paths.cache"))
    if done:
        st.divider()
        st.subheader("Already made")
        ready = [r for r in done if r["complete"]]
        for row in ready:
            if st.button(display_title(row["title"], row["video_id"]),
                         key=f"open_{row['video_id']}",
                         use_container_width=True):
                return {"mode": "open", "video_id": row["video_id"]}

        # Half-processed lectures are useful to a developer and confusing to
        # everyone else, so they are here rather than in the main list.
        unfinished = [r for r in done if not r["complete"]]
        if unfinished:
            with st.expander(f"{len(unfinished)} unfinished"):
                for row in unfinished:
                    if st.button(display_title(row["title"], row["video_id"]),
                                 key=f"open_{row['video_id']}",
                                 use_container_width=True):
                        return {"mode": "open", "video_id": row["video_id"]}

    st.divider()
    with st.expander("How well does it work?"):
        st.caption(
            "Measured, not estimated. Every number is reproduced by "
            "`python scripts/reproduce_all.py`, which writes the full tables "
            "to `evaluation/results/`.")
        for name, value, what in headline_numbers():
            left, right = st.columns([1, 2])
            left.metric(name, value)
            right.caption(what)

    with st.expander("Capture a live class"):
        st.markdown(
            "Record an online class as it happens and refresh the notes "
            "every few minutes:\n\n"
            "```\npython -m lecturelens.live_runner --id monday --minutes 50\n"
            "```\n"
            "It appears in the list above while it is still running."
        )

    return {"mode": "run" if go else "idle", "url": url, "upload": upload,
            "summariser": summariser, "device": device}


def main() -> None:
    config = _config()

    if st.session_state.get("video_id"):
        show(config, st.session_state["video_id"])
        return

    choice = landing(config)
    if choice["mode"] == "open":
        st.session_state["video_id"] = choice["video_id"]
        st.rerun()
    elif choice["mode"] == "run":
        source = choice["url"]
        if choice["upload"] is not None:
            raw = Path(config.resolve_path("paths.raw")) / choice["upload"].name
            raw.write_bytes(choice["upload"].getbuffer())
            source = str(raw)
        ctx = build_context(config, source, choice["device"],
                            choice["summariser"])
        run_with_progress(ctx)
        st.session_state["video_id"] = ctx.cache.video_id
        st.rerun()


if __name__ == "__main__":
    main()
