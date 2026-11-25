"""LectureLens on Streamlit Community Cloud — the finished notes, to read.

    https://share.streamlit.io  ->  entrypoint: deploy/streamlit_app.py

**This app does not run the pipeline, and cannot.** Community Cloud gives an
app between 690MB and 2.7GB of memory; `torch`, `paddlepaddle`, `mediapipe`,
`transformers`, `faster-whisper` and `pix2tex` together exceed that before a
single model is loaded, and transcribing a lecture takes minutes against a
request timeout. Deploying the full `app/streamlit_app.py` there would not
fail at the end of a run - it would fail at `pip install`.

So this is the reader half: the lectures already processed, their notes,
their pictures and their chapters, served from files committed beside it.
Anyone with the link can read what the system produced without installing
anything. Making notes from a *new* lecture is `app/streamlit_app.py` on a
machine with the models, which the page says rather than leaving somebody
hunting for a button that was never there.

Its dependencies are in `deploy/requirements.txt`, which Community Cloud
prefers over the repository root because it sits beside this entrypoint.
That file holds Streamlit and nothing else: everything this app needs from
`lecturelens` is in `app_support`, which imports only the standard library.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lecturelens.app_support import (                             # noqa: E402
    display_title,
    lecture_headline,
    strip_document_header,
    strip_html_tags,
    study_blocks,
)

CACHE = ROOT / "data" / "cache"

st.set_page_config(page_title="LectureLens", page_icon="📖",
                   layout="centered")

st.markdown("""
<style>
  .block-container { padding-top: 2.2rem; max-width: 46rem; }
  h1 { letter-spacing: -0.02em; }
  .stButton button { border-radius: 8px; font-weight: 600; }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def available() -> list[dict]:
    """The lectures shipped with this deployment, longest first."""
    import json

    out = []
    for directory in sorted(CACHE.glob("*/")):
        notes = directory / "notes.md"
        if not notes.is_file():
            continue
        metadata = {}
        meta_file = directory / "metadata.json"
        if meta_file.is_file():
            try:
                metadata = json.loads(meta_file.read_text(encoding="utf-8"))
            except (ValueError, OSError):
                metadata = {}
        head = lecture_headline(directory)
        # Only lectures written in the topic-organised format. A cache can
        # still hold notes from before that existed - one timestamped file
        # per keyframe section - and those read as a different product. The
        # count of `## 1.` headings is zero for them.
        if not head["topics"]:
            continue
        out.append({
            "video_id": directory.name,
            "title": display_title(metadata.get("title", ""), directory.name),
            "channel": metadata.get("channel") or metadata.get("uploader") or "",
            "url": (f"https://www.youtube.com/watch?v={directory.name}"
                    if metadata.get("title") else ""),
            **head,
        })
    return sorted(out, key=lambda r: -r["topics"])


@st.cache_data
def notes_body(video_id: str) -> str:
    text = (CACHE / video_id / "notes.md").read_text(encoding="utf-8")
    return strip_html_tags(strip_document_header(text))


def read_lecture(row: dict) -> None:
    directory = CACHE / row["video_id"]
    st.title(row["title"])
    line = [p for p in (row["channel"],
                        f"{row['topics']} topics",
                        f"about {row['minutes_to_read']} min to read") if p]
    st.caption(" · ".join(line))

    pdf = directory / "notes.pdf"
    if pdf.is_file():
        st.download_button("Download as PDF", pdf.read_bytes(),
                           file_name=f"{row['video_id']}-notes.pdf",
                           mime="application/pdf", type="primary",
                           use_container_width=True)
    if row["url"]:
        st.caption(f"[Watch the original lecture]({row['url']})")

    st.divider()
    for kind, payload, caption in study_blocks(
            notes_body(row["video_id"]), directory):
        if kind == "image":
            if Path(payload).is_file():
                st.image(payload, caption=caption or None,
                         use_container_width=True)
        else:
            st.markdown(payload)

    st.divider()
    if st.button("← All lectures"):
        st.session_state.pop("open", None)
        st.rerun()


def main() -> None:
    lectures = available()

    if st.session_state.get("open"):
        row = next((r for r in lectures
                    if r["video_id"] == st.session_state["open"]), None)
        if row:
            read_lecture(row)
            return
        st.session_state.pop("open", None)

    st.title("LectureLens")
    st.markdown(
        "Study notes made from lecture videos — using both what the lecturer "
        "**says** and what they **write on the board**."
    )

    if not lectures:
        st.info("No lectures have been published with this deployment yet.")
        return

    st.caption(f"{len(lectures)} lectures. Pick one to read.")
    for row in lectures:
        with st.container(border=True):
            st.markdown(f"**{row['title']}**")
            st.caption(" · ".join(p for p in (
                row["channel"], f"{row['topics']} topics",
                f"{row['pictures']} pictures",
                f"about {row['minutes_to_read']} min") if p))
            if st.button("Read the notes", key=f"open_{row['video_id']}",
                         use_container_width=True):
                st.session_state["open"] = row["video_id"]
                st.rerun()

    st.divider()
    st.caption(
        "This page shows lectures that have already been processed. Making "
        "notes from a new video runs speech recognition, four OCR models and "
        "a router, which needs more memory than a free cloud app is given — "
        "that part runs locally with `streamlit run app/streamlit_app.py`. "
        "The code is at "
        "[github.com/vedant-23-kedia/LectureLens]"
        "(https://github.com/vedant-23-kedia/LectureLens)."
    )


if __name__ == "__main__":
    main()
