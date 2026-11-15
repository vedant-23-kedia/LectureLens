"""LectureLens in the browser.

    streamlit run app/streamlit_app.py

Paste a YouTube URL or upload a lecture, watch the stages run, then read the
notes, the board, the quiz, the concept map and the chapters.

The decisions live in lecturelens/app_support.py so they can be tested; this
file is the UI and little else. The pipeline is long the first time and
instant afterwards, because every stage already caches to disk - so the app
offers any previously processed lecture rather than making a demo start with a
download.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lecturelens import pipeline                                  # noqa: E402
from lecturelens.app_support import (                             # noqa: E402
    TAB_ARTEFACTS,
    chapter_rows,
    load_artefact,
    missing_message,
    plan_stages,
    processed_lectures,
    quiz_score,
    run_stages,
)
from lecturelens.cache import Cache, video_id_for                  # noqa: E402
from lecturelens.config import load_config, load_env, resolve_device  # noqa: E402
from lecturelens.schema import format_timestamp                    # noqa: E402

st.set_page_config(page_title="LectureLens", page_icon="📖", layout="wide")


@st.cache_resource
def _config():
    load_env()
    return load_config()


def sidebar(config):
    """Source, options, and the lectures already processed."""
    st.sidebar.title("LectureLens")
    st.sidebar.caption(
        "Turns a lecture into notes from both what the lecturer says and what "
        "they write on the board."
    )

    cache_root = config.resolve_path("paths.cache")
    done = processed_lectures(cache_root)
    if done:
        labels = ["— new lecture —"] + [
            f"{'✅' if row['complete'] else '◻'} {row['title'][:48]}" for row in done
        ]
        choice = st.sidebar.selectbox("Open a processed lecture", labels)
        if choice != labels[0]:
            return {"mode": "open", "video_id": done[labels.index(choice) - 1]["video_id"]}

    st.sidebar.markdown("---")
    url = st.sidebar.text_input("YouTube URL", placeholder="https://youtu.be/...")
    upload = st.sidebar.file_uploader(
        "or upload", type=["mp4", "mkv", "mp3", "wav", "vtt", "srt", "txt"]
    )
    summariser = st.sidebar.selectbox(
        "Summariser", ["textrank", "bart"],
        help="BART rewrites and reads better; TextRank only ever uses the "
             "lecturer's own sentences, so it cannot invent anything.",
    )
    device = st.sidebar.selectbox("Device", ["auto", "cpu", "cuda"])
    go = st.sidebar.button("Run the pipeline", type="primary",
                           disabled=not (url or upload))

    # Live capture needs a loopback audio device and a real screen, so it runs
    # from a terminal rather than from inside a Streamlit callback - but what
    # it writes is an ordinary cache directory, so it shows up in the list
    # above and opens in these same tabs.
    st.sidebar.markdown("---")
    with st.sidebar.expander("Live class"):
        st.markdown(
            "Capture an online class as it happens, refreshing the notes "
            "every few minutes:\n\n"
            "```\npython -m lecturelens.live_runner --id monday --minutes 50\n```\n"
            "It appears in the list above while it runs."
        )
    return {"mode": "run" if go else "idle", "url": url, "upload": upload,
            "summariser": summariser, "device": device}


def build_context(config, source: str, device: str, summariser: str):
    config.data.setdefault("notes", {})["summarizer"] = summariser
    cache = Cache(
        root=config.resolve_path("paths.cache"),
        video_id=video_id_for(source),
        enabled=True,
    )
    return pipeline.PipelineContext(
        source=source, config=config, cache=cache,
        device=resolve_device(device), results={}, output_dir=None,
    )


def run_with_progress(ctx):
    """Execute the pipeline, showing which stage is running."""
    stages = plan_stages(pipeline.STAGES)
    bar = st.progress(0.0, text="starting")
    log_area = st.empty()
    done: list[str] = []

    def report(progress):
        if progress.name == "done":
            bar.progress(1.0, text="finished")
            return
        bar.progress(
            progress.fraction,
            text=f"Phase {progress.phase} · {progress.name} — {progress.description}",
        )
        if done:
            log_area.caption("done: " + ", ".join(done))
        done.append(progress.name)

    with st.spinner("Running — the first pass on a new lecture takes a few minutes"):
        outcome = run_stages(ctx, stages, on_progress=report)

    if outcome["failures"]:
        st.warning(
            "Some stages did not finish. The rest of the lecture is still "
            "shown below.\n\n"
            + "\n".join(f"- **{k}**: {v}" for k, v in outcome["failures"].items())
        )
    return outcome


# ----------------------------------------------------------------- the tabs

def tab_notes(cache_dir, video_id):
    notes = load_artefact(cache_dir, "notes")
    if not notes:
        st.info(missing_message("Notes", video_id))
        return

    stats = notes.get("stats", {})
    columns = st.columns(4)
    columns[0].metric("Sections", stats.get("sections", 0))
    columns[1].metric("Equations", stats.get("equations", 0))
    columns[2].metric("Exam hints", stats.get("exam_hints", 0))
    columns[3].metric("Off-topic dropped", stats.get("off_topic_dropped", 0))

    markdown = (Path(cache_dir) / "notes.md")
    if markdown.exists():
        st.download_button("Download notes.md", markdown.read_bytes(),
                           file_name="notes.md", mime="text/markdown")
    pdf = (Path(cache_dir) / "notes.pdf")
    if pdf.exists():
        st.download_button("Download notes.pdf", pdf.read_bytes(),
                           file_name="notes.pdf", mime="application/pdf")

    for section in notes["sections"]:
        label = section.get("title") or f"Section {section['index'] + 1}"
        with st.expander(f"{format_timestamp(section['start'])} · {label}",
                         expanded=section["index"] == 0):
            if section.get("summary"):
                st.markdown(section["summary"])
            if section.get("key_terms"):
                st.caption("Key terms: " + ", ".join(section["key_terms"]))
            if section.get("exam_hints"):
                for hint in section["exam_hints"]:
                    st.warning(hint, icon="📌")
            for item in section.get("board_text", []):
                st.markdown(f"> {str(item['content']).replace(chr(10), '  ' + chr(10))}")
            for equation in section.get("equations", []):
                st.latex(str(equation["content"]))


def tab_board(cache_dir, video_id):
    readings = load_artefact(cache_dir, "ocr_correct")
    if not readings:
        st.info(missing_message("Board", video_id))
        return

    if readings["stats"].get("live_pending"):
        # Live mode refreshes the notes from the audio while the class runs and
        # reads the board once at the end. Saying "0 board states" here would
        # claim the board was read and found empty, which is a different thing.
        st.info(
            "This class is still being captured. The board is read once the "
            "class ends, so the notes so far are from the audio alone."
        )
        return

    st.caption(
        f"{readings['stats'].get('boards', 0)} board states, "
        f"{readings['stats'].get('regions', 0)} regions read."
    )
    for reading in readings["readings"]:
        with st.expander(
            f"{format_timestamp(reading['timestamp'])} · board {reading['index']}"
        ):
            image = Path(reading.get("path", ""))
            if image.exists():
                st.image(str(image), use_container_width=True)
            for region in reading.get("regions", []):
                content = region.get("content")
                if isinstance(content, str) and content.strip():
                    st.text(f"[{region['used_label']}] {content[:400]}")


def tab_quiz(cache_dir, video_id):
    quiz = load_artefact(cache_dir, "quiz")
    if not quiz or not quiz.get("questions"):
        st.info(missing_message("Quiz", video_id))
        return

    questions = quiz["questions"]
    st.caption(
        f"{len(questions)} questions · "
        + ", ".join(f"{k}: {v}" for k, v in quiz["stats"].get("by_bloom", {}).items())
    )

    answers: dict[int, str] = {}
    with st.form("quiz"):
        for index, question in enumerate(questions):
            st.markdown(f"**{index + 1}. {question['question']}**")
            st.caption(f"Bloom's level: {question['bloom']} · "
                       f"{format_timestamp(question['timestamp'])}")
            answers[index] = st.radio(
                "Choose one", question["options"], key=f"q{index}",
                index=None, label_visibility="collapsed",
            )
        submitted = st.form_submit_button("Check my answers", type="primary")

    if submitted:
        score = quiz_score(questions, answers)
        st.metric("Score", f"{score['correct']}/{score['total']}",
                  f"{score['percent']}%")
        for index, question in enumerate(questions):
            chosen = answers.get(index)
            if chosen == question["answer"]:
                st.success(f"{index + 1}. {question['answer']}", icon="✅")
            else:
                st.error(
                    f"{index + 1}. answer: **{question['answer']}**"
                    + (f" (you chose {chosen})" if chosen else " (unanswered)"),
                    icon="❌",
                )


def tab_concept_map(cache_dir, video_id):
    html = Path(cache_dir) / "concept_map.html"
    graph = load_artefact(cache_dir, "concept_map")
    if not html.exists() and not graph:
        st.info(missing_message("Concept map", video_id))
        return

    if graph:
        stats = graph.get("stats", {})
        st.caption(f"{stats.get('nodes', 0)} concepts, "
                   f"{stats.get('relations_kept', 0)} relations "
                   f"(of {stats.get('relations_found', 0)} found).")
    if html.exists():
        st.components.v1.html(html.read_text(encoding="utf-8"), height=780,
                              scrolling=True)


def tab_chapters(cache_dir, video_id):
    segment = load_artefact(cache_dir, "segment")
    if not segment:
        st.info(missing_message("Chapters", video_id))
        return
    rows = chapter_rows(segment, load_artefact(cache_dir, "notes"), video_id)
    st.dataframe(rows, use_container_width=True, hide_index=True)


def show(config, video_id: str):
    cache_dir = config.resolve_path("paths.cache") / video_id
    metadata = load_artefact(cache_dir, "metadata") or {}
    st.title(metadata.get("title") or video_id)
    if metadata.get("channel"):
        st.caption(metadata["channel"])

    tabs = st.tabs(list(TAB_ARTEFACTS))
    for tab, render in zip(tabs, (tab_notes, tab_board, tab_quiz,
                                  tab_concept_map, tab_chapters)):
        with tab:
            render(cache_dir, video_id)


def main() -> None:
    config = _config()
    choice = sidebar(config)

    if choice["mode"] == "open":
        st.session_state["video_id"] = choice["video_id"]

    elif choice["mode"] == "run":
        source = choice["url"]
        if choice["upload"] is not None:
            raw = config.resolve_path("paths.raw") / choice["upload"].name
            raw.write_bytes(choice["upload"].getbuffer())
            source = str(raw)
        ctx = build_context(config, source, choice["device"], choice["summariser"])
        run_with_progress(ctx)
        st.session_state["video_id"] = ctx.cache.video_id

    if st.session_state.get("video_id"):
        show(config, st.session_state["video_id"])
    else:
        st.title("LectureLens")
        st.markdown(
            "Paste a YouTube lecture URL in the sidebar, or open one that has "
            "already been processed.\n\n"
            "The first pass on a new lecture takes a few minutes: it "
            "transcribes the audio, finds the board states, reads them, and "
            "fuses the two. Every stage is cached, so reopening is instant."
        )


if __name__ == "__main__":
    main()
