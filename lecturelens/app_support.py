"""The logic behind the Streamlit app, kept out of the UI so it can be tested.

A Streamlit script reruns top to bottom on every interaction, which makes
anything written inside it awkward to test and easy to break by accident. So
the parts that decide things - which stages to run, which lectures are already
processed, what to show for an artefact that is missing - live here and are
ordinary functions.

The pipeline is long: minutes for a lecture it has not seen. Two things make
that bearable in a browser, and both are already true of the pipeline rather
than invented for the app:

- every stage caches to disk, so a lecture processed once reopens instantly
- stages are independent and ordered, so progress can be reported per stage
  rather than as a spinner that says nothing
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

#: What the app shows, and which cached artefact each tab reads.
TAB_ARTEFACTS = {
    "Notes": "notes",
    "Board": "ocr_correct",
    "Chapters": "segment",
}


@dataclass
class StageProgress:
    """One step of a run, as the UI needs to show it."""

    name: str
    phase: int
    description: str
    index: int
    total: int

    @property
    def fraction(self) -> float:
        return self.index / max(1, self.total)


def processed_lectures(cache_root: Path) -> list[dict]:
    """Lectures already in the cache, most complete first.

    Lets someone open a finished lecture instead of waiting for a rerun, which
    is the difference between a demo that works and one that needs a coffee
    break first.
    """
    found: list[dict] = []
    for directory in sorted(Path(cache_root).glob("*/")):
        if not directory.is_dir():
            continue
        stages = {p.stem for p in directory.glob("*.json")}
        if not stages:
            continue
        title = directory.name
        metadata = directory / "metadata.json"
        if metadata.exists():
            try:
                title = json.loads(metadata.read_text(encoding="utf-8")).get(
                    "title", title) or title
            except (ValueError, OSError):
                pass
        found.append({
            "video_id": directory.name,
            "title": title,
            "stages": stages,
            "has_notes": "notes" in stages,
            "complete": "notes" in stages,
        })
    found.sort(key=lambda row: (not row["complete"], not row["has_notes"],
                                row["title"].lower()))
    return found


def load_artefact(cache_dir: Path, name: str) -> dict | None:
    """A cached stage result, or None when that stage has not run."""
    path = Path(cache_dir) / f"{name}.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError) as exc:
        log.warning("could not read %s: %s", path, exc)
        return None


def missing_message(tab: str, video_id: str) -> str:
    """What to say when a tab's artefact is not there.

    Naming the stage and the command is the difference between "nothing here"
    and something the reader can act on.
    """
    stage = TAB_ARTEFACTS.get(tab, "")
    return (
        f"No **{tab.lower()}** for this lecture yet. Run the `{stage}` stage:\n\n"
        f"```\npython -m lecturelens.pipeline \"{video_id}\" --stages {stage}\n```"
    )


def plan_stages(stage_list, selected: list[str] | None = None) -> list:
    """The stages a run will execute, in order."""
    built = [s for s in stage_list if s.implemented]
    if selected:
        wanted = set(selected)
        built = [s for s in built if s.name in wanted]
    return built


def run_stages(ctx, stages, on_progress=None) -> dict:
    """Run stages in order, reporting progress and surviving one failure.

    A stage that raises stops that stage, not the run. A lecture whose board
    cannot be read should still produce notes from its audio, and an app that
    shows nothing because one expert crashed is worse than one that shows most
    of the lecture and says what is missing.
    """
    results: dict = {}
    failures: dict[str, str] = {}
    total = len(stages)

    for index, stage in enumerate(stages, start=1):
        if on_progress:
            on_progress(StageProgress(
                name=stage.name, phase=stage.phase,
                description=stage.description, index=index - 1, total=total,
            ))
        try:
            results[stage.name] = stage.run(ctx)
            ctx.results[stage.name] = results[stage.name]
        except Exception as exc:                      # noqa: BLE001
            log.exception("stage %s failed", stage.name)
            failures[stage.name] = f"{type(exc).__name__}: {exc}"

    if on_progress:
        on_progress(StageProgress(
            name="done", phase=0, description="finished",
            index=total, total=total,
        ))
    return {"results": results, "failures": failures}


def chapter_rows(segment: dict, notes: dict | None, video_id: str | None) -> list[dict]:
    """Chapters for the app's table, titled from the notes when they exist."""
    from lecturelens.schema import format_timestamp

    titles = {}
    for note in (notes or {}).get("sections", []):
        if note.get("title"):
            titles[note["index"]] = note["title"]

    rows = []
    for section in (segment or {}).get("sections", []):
        start = float(section["start"])
        rows.append({
            "Time": format_timestamp(start),
            "Section": titles.get(section["index"], f"Section {section['index'] + 1}"),
            "Sentences": len(section.get("sentences", [])),
            "Link": (f"https://www.youtube.com/watch?v={video_id}&t={int(start)}s"
                     if video_id else ""),
        })
    return rows


# ------------------------------------------------- the app in plain English

#: The fourteen pipeline stages, grouped into the four things a person would
#: say the system is doing. A progress bar reading "Phase 3 - ocr_correct"
#: tells somebody waiting nothing they can use; "Reading what's written on
#: the board" tells them why it is slow and what it will have when it stops.
FRIENDLY_STEPS = (
    ("Listening to the lecture",
     ("ingest", "transcribe", "clean", "segment")),
    ("Watching the board",
     ("keyframes", "board_preprocess")),
    ("Reading what's written",
     ("board_route", "ocr", "ocr_correct", "transcript_route")),
    ("Writing your notes",
     ("align", "fuse", "notes", "export")),
)


def friendly_step(stage_name: str) -> str:
    """What to tell someone waiting, for the stage now running."""
    for label, members in FRIENDLY_STEPS:
        if stage_name in members:
            return label
    return "Working"


def step_number(stage_name: str) -> tuple[int, int]:
    """-> (which of the four steps this is, how many there are)."""
    for index, (_, members) in enumerate(FRIENDLY_STEPS, start=1):
        if stage_name in members:
            return index, len(FRIENDLY_STEPS)
    return 0, len(FRIENDLY_STEPS)


#: A line of the exported study notes, classified for rendering. Streamlit
#: cannot show a local image from inside a markdown string, so the document
#: has to be split into prose and pictures and handed to the right widget.
_IMAGE_LINE = re.compile(r"^!\[(?P<alt>[^\]]*)\]\((?P<path>[^)]+)\)\s*$")
_CAPTION_LINE = re.compile(r"^\*(?P<caption>[^*].*)\*\s*$")


def study_blocks(markdown: str, cache_dir) -> list[tuple[str, str, str]]:
    """Split exported notes into ("text"|"image", payload, caption) blocks.

    Consecutive prose is kept together so headings, lists and formulas reach
    Streamlit as one markdown string and render as a document rather than as
    a stack of disconnected lines.
    """
    blocks: list[tuple[str, str, str]] = []
    prose: list[str] = []

    def flush():
        if prose:
            text = "\n".join(prose).strip()
            if text:
                blocks.append(("text", text, ""))
            prose.clear()

    lines = (markdown or "").splitlines()
    for index, line in enumerate(lines):
        match = _IMAGE_LINE.match(line)
        if not match:
            prose.append(line)
            continue
        flush()
        # An exported figure is followed by its caption in italics; show it
        # as the image's caption rather than as a stray line of prose.
        caption = match.group("alt")
        following = lines[index + 1] if index + 1 < len(lines) else ""
        said = _CAPTION_LINE.match(following)
        if said:
            caption = said.group("caption")
        blocks.append(("image", str(Path(cache_dir) / match.group("path")),
                       caption))
    flush()

    # Drop the caption lines that have become image captions.
    cleaned: list[tuple[str, str, str]] = []
    captions = {b[2] for b in blocks if b[0] == "image" and b[2]}
    for kind, payload, caption in blocks:
        if kind == "text":
            kept = [l for l in payload.splitlines()
                    if not (_CAPTION_LINE.match(l)
                            and _CAPTION_LINE.match(l).group("caption") in captions)]
            payload = "\n".join(kept).strip()
            if not payload:
                continue
        cleaned.append((kind, payload, caption))
    return cleaned


def lecture_headline(cache_dir) -> dict:
    """The few numbers worth showing about a finished lecture.

    Deliberately not the pipeline's own stats. "Off-topic dropped: 23" is a
    fact about the discourse router; "12 topics, 8 pictures" is a fact about
    the thing the reader is holding.
    """
    directory = Path(cache_dir)
    notes_md = directory / "notes.md"
    text = notes_md.read_text(encoding="utf-8") if notes_md.exists() else ""
    words = len(re.findall(r"\S+", text))
    return {
        "topics": len(re.findall(r"^## \d+\.", text, re.M)),
        "pictures": text.count("!["),
        "words": words,
        "minutes_to_read": max(1, round(words / 200)),
        "has_pdf": (directory / "notes.pdf").exists(),
    }


def strip_document_header(markdown: str) -> str:
    """Remove the exported notes' own title block and contents list.

    The file is written to stand alone, so it opens with its title, the
    channel, a link to the video and a numbered contents list. The app draws
    all of that itself from the metadata, so rendering the markdown whole
    printed the title twice and the byline twice.

    The contents list goes too, and for a different reason: its entries are
    anchor links into a markdown document, and in Streamlit they lead
    nowhere. A dead link looks like a broken page. The "Jump to a part" tab
    does that job with timestamps that work.
    """
    lines = (markdown or "").splitlines()
    out, index = [], 0

    # The title and whatever sits between it and the first topic.
    if index < len(lines) and lines[index].startswith("# "):
        index += 1
        while index < len(lines) and not lines[index].startswith("## "):
            index += 1

    while index < len(lines):
        line = lines[index]
        if line.strip().lower() in ("## contents", "## chapters"):
            index += 1
            while index < len(lines) and not lines[index].startswith("## "):
                index += 1
            continue
        out.append(line)
        index += 1

    return "\n".join(out).strip("\n").lstrip("-").strip("\n")


#: HTML the exported notes use for small print. Streamlit renders markdown
#: with HTML disabled, so `<sub>` arrives on screen as literal angle
#: brackets around the timestamp line under every heading.
_HTML_TAG = re.compile(r"</?(?:sub|sup|small|br|details|summary)\b[^>]*>")


def strip_html_tags(markdown: str) -> str:
    """Drop the few HTML tags the notes use, which Streamlit shows raw."""
    return _HTML_TAG.sub("", markdown or "")


def display_title(title: str, video_id: str = "") -> str:
    """A lecture's name, without the keyword soup after it.

    Uploaded titles carry everything the channel wants a search engine to
    see: "Ray Optics In 15 Minutes | Rapid Revision JEE NEET KVPY | Class 12
    Physics (English) | Shreyas Sir". The part before the first separator is
    the lecture; the rest is advertising, and a list of those is unreadable.
    """
    text = (title or "").strip()
    if not text:
        return video_id
    head = re.split(r"\s*[|\u2013\u2014]\s*", text)[0].strip()
    # Some titles are only a tag before the separator ("NCERT Class 10"), so
    # a head too short to be a name keeps the original.
    return head if len(head) >= 12 else text


def pipeline_story(cache_dir, section_index: int) -> dict:
    """One section, shown as the four things that produced it.

    This is the demo view. The rest of the app hides the machine on purpose,
    because somebody who wants notes does not care which model read the
    board. Somebody evaluating the project cares about nothing else, and the
    claim being evaluated - that speech and board together beat either alone
    - is invisible in a finished page of notes.

    So: what was said, what was written, what the transcript repaired in the
    reading, and the note the two produced together.
    """
    directory = Path(cache_dir)
    fused = load_artefact(directory, "fuse") or {}
    section = next((s for s in fused.get("sections", [])
                    if s.get("index") == section_index), {})

    spoken = [
        {"text": s.get("text", ""), "label": s.get("label", ""),
         "start": s.get("start", 0.0), "exam_hint": bool(s.get("exam_hint"))}
        for s in section.get("sentences", []) if s.get("text")
    ]

    board, seen = [], set()
    for item in section.get("board_items") or []:
        content = str(item.get("content") or "").strip()
        if not content or content in seen:
            continue
        seen.add(content)
        board.append({
            "content": content,
            "label": item.get("label", ""),
            "trust": item.get("trust", ""),
            "image": item.get("path", ""),
            "timestamp": item.get("timestamp", 0.0),
        })

    # Corrections are recorded per region of a board, and a section covers
    # several boards, so they are gathered by the timestamps this section
    # spans rather than by any identifier the two files share.
    corrections = []
    readings = (load_artefact(directory, "ocr_correct") or {}).get("readings", [])
    start, end = section.get("start", 0.0), section.get("end", 0.0)
    for reading in readings:
        when = float(reading.get("timestamp") or 0.0)
        if not (start <= when <= end):
            continue
        for region in reading.get("regions") or []:
            for fix in ((region.get("correction") or {}).get("corrections") or []):
                corrections.append({
                    "original": fix.get("original", ""),
                    "corrected": fix.get("corrected", ""),
                    "source": fix.get("source", ""),
                    "score": fix.get("score", 0.0),
                })

    notes = load_artefact(directory, "notes") or {}
    written = next((s.get("summary", "") for s in notes.get("sections", [])
                    if s.get("index") == section_index), "")

    return {"title": section.get("title") or f"Part {section_index + 1}",
            "start": section.get("start", 0.0),
            "spoken": spoken, "board": board,
            "corrections": corrections, "note": written}


def headline_numbers() -> list[tuple[str, str, str]]:
    """The measured results, for a panel in the demo.

    Hard-coded from `evaluation/results/`, deliberately: the app must open
    in a presentation without first running an hour of cross-validation, and
    a number typed here that disagrees with the tables is caught by the test
    beside this function rather than by somebody in the room.
    """
    return [
        ("Board router", "73.2%",
         "accuracy, 5-fold CV — CLIP zero-shot gets 70.3%"),
        ("Discourse router", "56.5%",
         "macro F1 — TF-IDF+LogReg 39.9%, DistilBERT 22.1%"),
        ("OCR", "12.4-52.6%",
         "character error rate across 4 lectures, 31 hand-transcribed frames"),
        ("The board's value", "+3.5",
         "ROUGE-1 points BART gains when given the board as well as the speech"),
        ("Notes quality", "0 faults",
         "on all 4 lectures, against 7 fault types a human review found"),
    ]
