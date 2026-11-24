"""The study document: the notes organised to be learned from.

`markdown_export` writes the lecture. This writes the subject. The difference
is what the review asked for, and it is mostly a matter of what is left out:

- **Timestamps**, except one per topic. A link per heading, per figure and per
  cross-reference turned the notes into an index of the video. One link at the
  head of a topic is enough to find the explanation again, which is the only
  thing a timestamp is genuinely for.
- **Transcripts.** Thirty-five collapsed transcript blocks is the lecture
  pasted in beside its own summary.
- **Per-section key-term lists.** Thirty-four of them, overlapping heavily.
  They become one glossary at the end, which is what they were trying to be.
- **Cross-reference lines.** `"over here" refers to the slide above` resolves
  a pointing gesture, which matters when reading along with the video and is
  noise when reading the notes on their own.
- **Figures that carry nothing**, and figures already shown. Both are handled
  upstream in `lecturelens.vision.figures`.

What is deliberately kept at full length: formulas, definitions and exam
hints. They are the short, dense, memorisable part - exactly what should not
be compressed to make a document shorter.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

from lecturelens.schema import format_timestamp
from lecturelens.vision.figures import (
    image_path,
    relative_image_path,
    select_figures,
)

log = logging.getLogger(__name__)

#: Figures per topic. A topic spans several sections, so the per-section cap
#: would let six or seven through and recreate the contact sheet.
MAX_FIGURES_PER_TOPIC = 2

#: Terms in the closing glossary. Beyond this it stops being a glossary.
MAX_GLOSSARY = 30


def youtube_link(video_id: str, seconds: float) -> str:
    return f"https://www.youtube.com/watch?v={video_id}&t={int(seconds)}s"


def _strip_meta(text: str) -> str:
    """Remove the sentences that describe the recording rather than the topic.

    The prompt forbids these and the model mostly obeys. "Mostly" is why this
    exists - but it only deletes a whole sentence, never a clause, because
    cutting a clause out of generated prose leaves it ungrammatical, which is
    a worse fault than the one being fixed.
    """
    pattern = re.compile(
        r"(?:the (?:lecturer|speaker|teacher|instructor|video|recording|board|"
        r"slide|diagram)\b|as (?:shown|seen) (?:above|below)|in this section)",
        re.IGNORECASE)

    # Line by line, because the document is mostly bullets. Splitting the
    # whole body on sentence boundaries and rejoining with spaces - which is
    # what this did first - collapsed every list into one run-on paragraph,
    # so a topic's memorisable part arrived as prose with stray hyphens in
    # it. Line structure is the output here, not incidental whitespace.
    lines = []
    for line in (text or "").split("\n"):
        if not line.strip():
            lines.append(line)
            continue
        kept = []
        for sentence in re.split(r"(?<=[.!?])\s+", line):
            if pattern.search(sentence) and len(sentence.split()) < 30:
                log.debug("study: dropped a sentence about the recording")
                continue
            kept.append(sentence)
        if kept:
            lines.append(" ".join(kept))
    return "\n".join(lines).strip()


#: Labels allowed into a figure caption, and how long each may be. OCR
#: inside a figure returns everything written in it, and joining the lot gave
#: "Wateh videos on globalisation, an interactive, group disc, sion to,
#: enumerate, e concept of" under a diagram. A caption names a figure; past
#: a few short labels it is reproducing the slide badly.
MAX_CAPTION_LABELS = 3
MAX_CAPTION_LABEL_CHARS = 28


def study_caption(labels, topic_title: str) -> str:
    """A caption that names the figure, or names the topic and stops.

    Deliberately quicker to give up than `figure_caption`. In the full
    record a messy caption is a readable trace of what OCR saw; in a study
    document it is the loudest piece of noise on the page.
    """
    from lecturelens.experts.notes import is_attribution
    from lecturelens.vision.figures import is_caption_worthy

    clean = [str(label).strip() for label in (labels or [])
             if str(label).strip()
             and not is_attribution(str(label))
             and is_caption_worthy(str(label))
             and len(str(label).strip()) <= MAX_CAPTION_LABEL_CHARS]
    if clean and len(clean) <= MAX_CAPTION_LABELS:
        return ", ".join(clean)
    # Nothing worth saying. Returning the topic's own title instead printed
    # the same line under two figures in a row, which reads as a fault
    # rather than as a caption; the figure sits under its heading and says
    # what it says. The caller still puts the title in the alt text.
    return ""


#: An exam hint is quoted verbatim, because a hint rewritten is a hint lost.
#: That holds for a sentence and not for a paragraph: one hint arrived as
#: eighty words of unedited speech ("Come and see These three areas are
#: available, so if we move ahead according to these three areas..."), which
#: in a revision document is filler wearing a label.
MAX_HINT_WORDS = 45
MAX_HINTS_PER_TOPIC = 2


#: A "hint" that is advice about watching the lecture rather than about the
#: subject: "make sure you put on your earphones and see this video again
#: and again". True of the lecture, useless in a document about optics.
_ABOUT_THE_RECORDING = re.compile(
    r"\bthis video\b|\bthis lecture\b|\bwatch\b|\bearphones?\b|\bsubscribe\b"
    r"|\bchannel\b|\bcomment\b|\bdescription\b", re.IGNORECASE)


def usable_hints(hints, limit: int = MAX_HINTS_PER_TOPIC) -> list[str]:
    """The hints short enough to still be hints, shortest first."""
    short = [h for h in hints or []
             if len(str(h).split()) <= MAX_HINT_WORDS
             and not _ABOUT_THE_RECORDING.search(str(h))]
    return sorted(short, key=lambda h: len(str(h).split()))[:limit]


#: A definition that describes the recording rather than the subject. The
#: economics lecture produced "For example, this is the reference of that
#: screenshot which is the circular of CBC", printed under a bold
#: **Definitions** heading where a reader will trust it.
_NOT_A_DEFINITION = re.compile(
    r"screenshot|this is the reference|\bthis video\b|\bslide\b|^for example",
    re.IGNORECASE)


def usable_definitions(definitions) -> list[str]:
    """Definitions that define something."""
    out = []
    for definition in definitions or []:
        text = str(definition).strip()
        if len(text.split()) < 4 or _NOT_A_DEFINITION.search(text):
            log.debug("study: dropped a non-definition")
            continue
        out.append(text)
    return out


def topic_markdown(topic, number: int, video_id: str | None,
                   base_dir: Path | None, already_shown: set[str],
                   cache_dir: Path | None = None) -> str:
    """One topic: heading, prose, formulas, a figure or two, hints."""
    lines = [f"## {number}. {topic.title}", ""]

    # The one timestamp this topic gets. It is on its own line under the
    # heading rather than inside it, so the contents page and the headings
    # both read as a syllabus instead of a playlist.
    if video_id:
        lines += [f"<sub>[Watch this part]({youtube_link(video_id, topic.start)})"
                  f" · {format_timestamp(topic.start)}</sub>", ""]

    body = _strip_meta(topic.body)
    if body:
        lines += [body, ""]

    # No Definitions block. The definitions are given to the condensing
    # pass, which puts them where they belong in the prose, so printing
    # them again below it said everything twice - once rewritten, once as
    # the raw spoken sentence it came from ("Now the first law says that
    # the incident ray and the reflected ray both make the same angles...").
    # `usable_definitions` still exists for callers that want the list; the
    # full record in notes_full.md keeps every one of them.

    # Formulas the condensing pass did not already place in the prose. A
    # formula printed twice on one page reads as two different results.
    #
    # Compared through `formula_key`, not as strings: the apparent-depth
    # shift reached the prose and the list with different spacing and one
    # extra pair of braces, and a string comparison published both.
    from lecturelens.mathtext import _SPANS, formula_key

    placed = set()
    for _, pattern in _SPANS:
        placed.update(formula_key(m.group(1)) for m in pattern.finditer(body))
    missing = [f for f in topic.formulas if formula_key(f) not in placed]
    if missing:
        lines += ["**Key formulas**", ""]
        for latex in missing:
            lines += ["$$", latex, "$$", ""]

    figures = select_figures(topic.figures)
    shown = 0
    for item in figures:
        if shown >= MAX_FIGURES_PER_TOPIC:
            break
        path = image_path(item)
        if not path or path in already_shown:
            continue
        # The published picture is a real video frame chosen for being
        # unobstructed, not the OCR-preprocessed crop with the lecturer
        # blurred out of it. See lecturelens.vision.source_crop.
        display = _source(cache_dir).display_path(path) if cache_dir else path
        if display is None:
            # A crop of the lecturer, not of the board.
            already_shown.add(path)
            continue
        already_shown.add(path)
        labels = (item.get("content") or {}).get("labels") if isinstance(
            item.get("content"), dict) else None
        caption = study_caption(labels, topic.title)
        alt = caption or f"Figure from {topic.title}"
        lines.append(f"![{alt}]({relative_image_path(display, base_dir)})")
        if caption:
            lines.append(f"*{caption}*")
        lines.append("")
        shown += 1

    hints = usable_hints(topic.hints)
    if hints:
        lines += ["> **Remember:** " + " ".join(hints), ""]

    return "\n".join(lines)


_SOURCES: dict[str, object] = {}


def _source(cache_dir: Path):
    """One `FigureSource` per lecture, so its JSON is read once."""
    from lecturelens.vision.source_crop import FigureSource

    key = str(cache_dir)
    if key not in _SOURCES:
        _SOURCES[key] = FigureSource(cache_dir)
    return _SOURCES[key]


def glossary(sections: list[dict], limit: int = MAX_GLOSSARY) -> list[str]:
    """One list of terms for the document, in order of first appearance."""
    seen, terms = set(), []
    for section in sections:
        for term in section.get("key_terms") or []:
            text = str(term).strip()
            key = text.lower()
            if text and key not in seen:
                seen.add(key)
                terms.append(text)
    return terms[:limit]


def build_study_markdown(topics, sections: list[dict], title: str,
                         video_id: str | None = None,
                         metadata: dict | None = None,
                         base_dir: Path | None = None,
                         cache_dir: Path | None = None) -> str:
    """The whole study document."""
    metadata = metadata or {}
    out = [f"# {title}", ""]

    source = metadata.get("channel") or metadata.get("uploader")
    byline = [p for p in (source,) if p]
    if video_id:
        byline.append(f"[Watch the lecture](https://www.youtube.com/watch?v={video_id})")
    if byline:
        out += ["*" + " · ".join(byline) + "*", ""]

    out += ["## Contents", ""]
    for number, topic in enumerate(topics, 1):
        anchor = re.sub(r"[^a-z0-9\s-]", "", topic.title.lower()).strip()
        anchor = re.sub(r"\s+", "-", f"{number}-{anchor}")
        out.append(f"{number}. [{topic.title}](#{anchor})")
    out += ["", "---", ""]

    already_shown: set[str] = set()
    for number, topic in enumerate(topics, 1):
        out.append(topic_markdown(topic, number, video_id, base_dir,
                                  already_shown, cache_dir))
        out.append("")

    terms = glossary(sections)
    if terms:
        out += ["---", "", "## Key terms", "",
                ", ".join(f"`{t}`" for t in terms), ""]

    # Tidied here rather than only at render time, so the Markdown a reader
    # opens says what the PDF says: `$50$` is the number 50 in both, and a
    # digit OCR returned in bold is a digit in both.
    from lecturelens.mathtext import tidy_math

    markdown, counts = tidy_math("\n".join(out))
    if any(counts.values()):
        log.info("study: %d maths span(s) unwrapped as text, %d tidied",
                 counts["unwrapped"], counts["tidied"])
    return markdown.rstrip() + "\n"
