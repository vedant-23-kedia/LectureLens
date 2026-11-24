"""Type out board text, with both pictures in front of you.

    streamlit run app/transcribe_app.py

Hand-editing the JSON skeletons works and is miserable: eighteen boards,
each wanting two readings, in a file where one stray comma breaks the lot.
This shows the two pictures side by side with a box under each.

**There is no Save button.** Moving to another board writes the current one
to disk, through a temporary file, so closing the browser loses nothing.

**Two boxes, and the second one is the point.** `text` is what you can read
in the image OCR was given - if the crop or the lecturer cut a word in half,
cut it in half here too. `slide_text` is what the slide actually says, whole.
Most boards are clean and the two are identical, which is what **Same as
above** is for.

The reason for the second box is a measurement that cannot work without it.
The correction stage repairs OCR using what the lecturer said, so its whole
job is restoring characters the image lost. Scored against `text` alone,
every success counts as an error: on one physics board the lecturer covers
the start of three lines, the image reads `ocal length`, the transcription
says `ocal length`, and `ocal` -> `focal` is marked wrong. `slide_text` is
the only reference that can tell whether the stage helps.

The decisions live in lecturelens/labeling_support.py and are tested; this
file is the UI.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lecturelens.labeling_support import (                      # noqa: E402
    finalise_transcriptions,
    load_transcriptions,
    put_transcription,
    save_transcriptions,
    transcription_done,
    transcription_progress,
)

ROOT = Path(__file__).resolve().parent.parent
LABELS = ROOT / "data" / "labels"
BUNDLE = LABELS / "transcription_bundle"


def sheets() -> list[Path]:
    """Every unfinished transcription sheet, and any finished ones."""
    return sorted(LABELS.glob("board_text_*.todo.json"))


def image_for(video_id: str, entry: dict, key: str) -> Path | None:
    name = entry.get(key)
    if not name:
        return None
    path = BUNDLE / video_id / name
    return path if path.exists() else None


def flush(path: Path, store: dict, entry: dict) -> None:
    """Write whatever is in the boxes for `entry` back to disk."""
    index = int(entry["index"])
    put_transcription(
        store, index,
        st.session_state.get(f"text_{index}", ""),
        st.session_state.get(f"slide_{index}", ""),
        st.session_state.get(f"partial_{index}", False),
        st.session_state.get(f"note_{index}", ""),
    )
    save_transcriptions(path, store)


def main() -> None:
    st.set_page_config(page_title="Board transcription", layout="wide")
    st.title("Board transcription")

    # Spelled out, with an example, because the first run of this came back
    # with six boards of commentary - "its perfect", "word is cut off" -
    # rather than six boards of transcription. The page had asked to "type
    # what you can read", which reads as an invitation to report on the
    # picture as easily as to copy it out.
    st.info(
        "**Copy out the words printed on the board.** Not a comment about "
        "them, not whether they look right - the actual words, so the "
        "computer's reading can be compared against yours letter by letter."
        "

"
        "If the board says *GLOBALISATION AND THE INDIAN ECONOMY · What "
        "is Globalisation?*, that is what goes in the box. Keep the board's "
        "own spelling, typos and all.")

    available = sheets()
    if not available:
        st.info(
            "No sheets to fill in. Make some with:\n\n"
            "`.venv/Scripts/python.exe scripts/make_transcription_bundle.py --all`")
        return

    names = [p.name.replace("board_text_", "").replace(".todo.json", "")
             for p in available]
    chosen = st.sidebar.selectbox("Lecture", names)
    path = available[names.index(chosen)]
    store = load_transcriptions(path)
    entries = store.get("transcriptions", [])
    if not entries:
        st.warning("This sheet has no boards in it.")
        return

    done, total = transcription_progress(store)
    st.sidebar.progress(done / total if total else 0.0)
    st.sidebar.caption(f"{done} of {total} boards done")

    # Jump straight to the first unfinished board, so reopening the page
    # carries on rather than starting from the top again.
    state_key = f"position_{chosen}"
    if state_key not in st.session_state:
        st.session_state[state_key] = next(
            (i for i, e in enumerate(entries) if not transcription_done(e)), 0)
    position = max(0, min(st.session_state[state_key], len(entries) - 1))
    entry = entries[position]
    index = int(entry["index"])

    st.caption(
        f"Board {position + 1} of {len(entries)} "
        f"· board index {index} at {float(entry['timestamp']):.0f}s "
        f"· {'done' if transcription_done(entry) else 'not done yet'}")

    # Stacked, not side by side. Side by side halves each image's width, and
    # a 1600px board at 550px is unreadable - which makes the page useless
    # for the one thing it is for. Hover any image for Streamlit's expand
    # button, or open the file itself from the caption.
    st.subheader("1. What OCR was given")
    picture = image_for(chosen, entry, "_ocr_input_image")
    if picture:
        st.image(str(picture), use_container_width=True)
        st.caption(f"`{picture}`")
    else:
        st.warning("image missing")
    st.text_area(
        "**Copy out the words you can see in the picture above.** Where a "
        "word is cut off or hidden, copy it cut off.",
        value=entry.get("text", ""), key=f"text_{index}", height=160,
        placeholder="GLOBALISATION AND THE INDIAN ECONOMY  What is "
                    "Globalisation?  The process of rapid integration or "
                    "interconnection...")

    st.divider()
    st.subheader("2. What the slide really says")
    picture = image_for(chosen, entry, "_slide_image")
    if picture:
        st.image(str(picture), use_container_width=True)
        st.caption(f"`{picture}`")
    else:
        st.info("No clean frame was found for this board - use the picture "
                "above and the video.")
    if st.button("↑ Same as what I typed above", use_container_width=True):
        st.session_state[f"slide_{index}"] = st.session_state.get(
            f"text_{index}", "")
        flush(path, store, entry)
        st.rerun()
    st.text_area(
        "**Copy out the same words, but complete** - any word the picture "
        "above cut in half, write out in full. Usually identical to the box "
        "above, in which case use the button.",
        value=entry.get("slide_text", ""), key=f"slide_{index}", height=160,
        placeholder="The same words again, with nothing cut off.")

    st.checkbox(
        "Part of this board is too hidden to read - I left it out",
        value=bool(entry.get("partial")), key=f"partial_{index}")
    st.text_input("Note (what was hidden, anything odd)",
                  value=entry.get("note", ""), key=f"note_{index}")

    st.divider()
    back, forward, _ = st.columns([1, 1, 3])
    if back.button("← Previous", use_container_width=True,
                   disabled=position == 0):
        flush(path, store, entry)
        st.session_state[state_key] = position - 1
        st.rerun()
    if forward.button("Save and next →", type="primary",
                      use_container_width=True,
                      disabled=position >= len(entries) - 1):
        flush(path, store, entry)
        st.session_state[state_key] = position + 1
        st.rerun()

    st.sidebar.divider()
    if st.sidebar.button("Save this board", use_container_width=True):
        flush(path, store, entry)
        st.sidebar.success("saved")

    # Promotion is all or nothing: a half-finished sheet under the real name
    # would feed blank references into CER, where an empty reference scores
    # a perfect reading as 100% error.
    st.sidebar.divider()
    if done == total:
        if st.sidebar.button("Finish this lecture", type="primary",
                             use_container_width=True):
            flush(path, store, entry)
            final = finalise_transcriptions(path)
            if final:
                st.sidebar.success(f"written to {final.name}")
                st.balloons()
    else:
        st.sidebar.caption(
            f"{total - done} board(s) still blank. The sheet is promoted to "
            f"`board_text_{chosen}.json`, which the evaluation reads, only "
            "once every board has both readings.")


if __name__ == "__main__":
    main()
