"""Markdown export: the notes a student actually reads.

The structure follows the brief - per section, "what was explained" beside
"what was on the board" - and the ordering is deliberate. A reader skimming for
revision wants the summary first, the board content next (that is what they
copied down in the lecture and want to check), and the full transcript last, if
at all.

Three things are presented rather than summarised, because summarising them
destroys them:

- **exam hints**, quoted verbatim. "Remember the sign convention" *is* the
  content; a paraphrase of it is nothing.
- **equations**, as LaTeX inside `$$`, so the PDF renders real mathematics
  instead of a mangled transliteration.
- **uncertain board readings**, marked. A hedged line can be judged by the
  reader; a confidently wrong one cannot.

Timestamps are links back into the video, which is the whole point of keeping
the word-level timeline honest through Phases 1 to 5.
"""

from __future__ import annotations

import logging
from pathlib import Path

from lecturelens.schema import format_timestamp
from lecturelens.vision.figures import (
    figure_caption,
    image_path,
    relative_image_path,
    select_figures,
)

log = logging.getLogger(__name__)


def youtube_link(video_id: str, seconds: float) -> str:
    return f"https://www.youtube.com/watch?v={video_id}&t={int(seconds)}s"


def _clean_latex(latex: str) -> str:
    """Strip the wrappers pix2tex sometimes emits around an expression."""
    text = (latex or "").strip()
    for prefix in ("\\scriptstyle", "\\textstyle", "\\displaystyle"):
        if text.startswith(prefix):
            text = text[len(prefix):].strip()
    return text


def diagram_caption(labels: list[str] | None, max_labels: int = 6,
                    max_chars: int = 110) -> str:
    """A caption from a diagram's detected labels.

    OCR returns every scrap of text inside a figure, so joining them all gives
    a seventeen-item "caption" that repeats the slide and carries the
    presenter's handle. A caption identifies the figure; it is not a second
    copy of the board. The labels are still available in full in the cached
    notes for anything that wants them.
    """
    from lecturelens.experts.notes import is_attribution

    if not labels:
        return "Board diagram"
    cleaned = [
        str(label).strip() for label in labels
        if str(label).strip() and not is_attribution(str(label))
    ]
    if not cleaned:
        return "Board diagram"

    caption = ", ".join(cleaned[:max_labels])
    if len(caption) > max_chars:
        caption = caption[:max_chars].rsplit(",", 1)[0].rstrip(" ,") + "…"
    return caption or "Board diagram"


def section_markdown(notes: dict, video_id: str | None, include_transcript: bool,
                     base_dir: Path | None = None) -> str:
    """One section."""
    stamp = format_timestamp(notes["start"])
    heading = notes.get("title") or f"Section {notes['index'] + 1}"
    if video_id:
        head = f"## {heading}\n\n[{stamp}]({youtube_link(video_id, notes['start'])})"
    else:
        head = f"## {heading}\n\n`{stamp}`"

    lines = [head, ""]

    # The notes themselves, with no heading above them. When the summariser
    # merged speech and board into one narrative there is nothing to separate,
    # and "What was explained" sitting over a paragraph reads as a machine
    # report rather than as notes.
    if notes.get("summary"):
        lines += [notes["summary"], ""]

    if notes.get("key_terms"):
        lines += ["**Key terms:** " + ", ".join(
            f"`{t}`" for t in notes["key_terms"]), ""]

    if notes.get("definitions"):
        lines += ["### Definitions", ""]
        lines += [f"- {d}" for d in notes["definitions"]] + [""]

    board_text = notes.get("board_text") or []
    equations = notes.get("equations") or []
    diagrams = notes.get("diagrams") or []
    # Board text is quoted underneath only when the summariser could not weave
    # it into the prose. An integrated summary already contains it, and
    # repeating it as a block quote recreates the split this format was
    # rewritten to remove. Formulas and figures keep their place either way:
    # a reader wants to see those set out, whoever wrote the surrounding
    # sentences.
    integrated = notes.get("summariser") == "integrated"

    if not integrated and board_text:
        lines += ["### From the board", ""]
        for item in board_text:
            body = str(item["content"]).strip().replace("\n", "  \n")
            mark = " _(uncertain reading)_" if item.get("uncertain") else ""
            lines += [f"> {body}{mark}", ""]

    for item in equations:
        latex = _clean_latex(str(item["content"]))
        if latex:
            lines += ["$$", latex, "$$", ""]

    # Not every figure the router found: a lecturer leaves a diagram on screen
    # while talking, so the same figure is captured on board after board and
    # one section arrived with five near-identical crops of it.
    for item in select_figures(diagrams):
        path = image_path(item)
        if not path:
            continue
        labels = (item.get("content") or {}).get("labels") if isinstance(
            item.get("content"), dict) else None
        caption = figure_caption(labels, notes.get("title") or "")
        shown = relative_image_path(path, base_dir)
        lines += [f"![{caption}]({shown})", f"*{caption}*", ""]

    if notes.get("exam_hints"):
        lines += ["### Exam hints", ""]
        # Verbatim, deliberately: a hint rewritten is a hint lost.
        lines += [f"- {h}" for h in notes["exam_hints"]] + [""]

    for link in notes.get("references") or []:
        mention = link.get("mention", {})
        lines += [
            f"_\"{mention.get('text', '')}\" at "
            f"{format_timestamp(mention.get('start', 0))} refers to the "
            f"{link.get('region_label', 'board item')} above._",
            "",
        ]

    if include_transcript and notes.get("explained"):
        lines += ["<details><summary>Full transcript of this section</summary>", ""]
        lines += [" ".join(notes["explained"]), "", "</details>", ""]

    return "\n".join(lines)


def build_markdown(
    sections: list[dict],
    title: str,
    video_id: str | None = None,
    metadata: dict | None = None,
    include_transcript: bool = True,
    base_dir: Path | None = None,
) -> str:
    """The whole document, chapters first."""
    metadata = metadata or {}
    out = [f"# {title}", ""]

    source = metadata.get("channel") or metadata.get("uploader")
    if source:
        out += [f"*{source}*", ""]
    if video_id:
        out += [f"[Watch the lecture](https://www.youtube.com/watch?v={video_id})", ""]

    out += ["## Chapters", ""]
    for notes in sections:
        stamp = format_timestamp(notes["start"])
        heading = notes.get("title") or f"Section {notes['index'] + 1}"
        if video_id:
            out.append(f"- [{stamp}]({youtube_link(video_id, notes['start'])}) {heading}")
        else:
            out.append(f"- `{stamp}` {heading}")
    out += [""]

    hints = [(n, h) for n in sections for h in (n.get("exam_hints") or [])]
    if hints:
        out += ["## Exam hints at a glance", ""]
        for notes, hint in hints:
            stamp = format_timestamp(notes["start"])
            out.append(f"- `{stamp}` {hint}")
        out += [""]

    out += ["---", ""]
    for notes in sections:
        out.append(section_markdown(notes, video_id, include_transcript, base_dir))
        out.append("---")
        out.append("")
    return "\n".join(out).rstrip() + "\n"


def write_markdown(markdown: str, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(markdown, encoding="utf-8")
    log.info("wrote %s (%d characters)", path, len(markdown))
    return path
