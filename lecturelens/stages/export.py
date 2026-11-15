"""Phase 6 stage: write the notes out.

Markdown is the source of truth and the PDF is rendered from it, so the two
cannot drift. Output goes to the video's cache directory unless `--output` says
otherwise, which keeps a run self-contained.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

log = logging.getLogger(__name__)


def _notes(ctx) -> list[dict]:
    from lecturelens.stages.notes import stage_notes

    data = ctx.results.get("notes") or stage_notes(ctx)
    return data.get("sections", [])


def _quiz(ctx) -> dict:
    from lecturelens.stages.quiz import stage_quiz

    return ctx.results.get("quiz") or stage_quiz(ctx)


def _concept_map(ctx) -> dict:
    from lecturelens.stages.concept_map import stage_concept_map

    return ctx.results.get("concept_map") or stage_concept_map(ctx)


def _title(ctx, metadata: dict) -> str:
    title = (metadata or {}).get("title")
    return title or f"Lecture notes - {ctx.cache.video_id}"


def stage_export(ctx) -> dict:
    """Write notes.md, and notes.pdf when Chromium is available."""
    from lecturelens.export.markdown_export import build_markdown, write_markdown
    from lecturelens.export.pdf_export import write_pdf

    sections = _notes(ctx)
    if not sections:
        log.warning("export: nothing to write")
        return {"files": {}, "stats": {"sections": 0}}

    out_dir = Path(ctx.output_dir) if getattr(ctx, "output_dir", None) else Path(ctx.cache.dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    metadata_path = Path(ctx.cache.dir) / "metadata.json"
    metadata = {}
    if metadata_path.exists():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            metadata = {}

    # A video id makes the timestamps clickable; a local file has none, and
    # the notes then show plain timestamps rather than broken links.
    video_id = ctx.cache.video_id if str(ctx.source or "").startswith("http") else None
    title = _title(ctx, metadata)

    markdown = build_markdown(
        sections, title=title, video_id=video_id, metadata=metadata,
        include_transcript=ctx.config.get("export.include_transcript", True),
    )
    md_path = write_markdown(markdown, out_dir / "notes.md")

    files = {"markdown": str(md_path)}
    if ctx.config.get("export.pdf", True):
        pdf_path = write_pdf(
            markdown, out_dir / "notes.pdf", title=title,
            base=Path(ctx.cache.dir),
        )
        if pdf_path:
            files["pdf"] = str(pdf_path)
        else:
            files["html"] = str((out_dir / "notes.html"))

    # The brief asks one command to produce four artefacts, so export pulls
    # the quiz and the concept map rather than leaving them to be requested
    # separately. Each is optional: a failure in one should not cost the
    # others, because partial notes beat no notes.
    try:
        quiz = _quiz(ctx)
        quiz_path = out_dir / "quiz.json"
        quiz_path.write_text(
            json.dumps({"questions": quiz["questions"], "stats": quiz["stats"]},
                       indent=1, ensure_ascii=False),
            encoding="utf-8",
        )
        files["quiz"] = str(quiz_path)
    except Exception as exc:
        log.warning("export: quiz unavailable (%s)", exc)

    try:
        concept_map = _concept_map(ctx)
        path = concept_map.get("stats", {}).get("path")
        if path:
            files["concept_map"] = str(path)
    except Exception as exc:
        log.warning("export: concept map unavailable (%s)", exc)

    stats = {
        "sections": len(sections),
        "characters": len(markdown),
        "equations": sum(len(s.get("equations") or []) for s in sections),
        "diagrams": sum(len(s.get("diagrams") or []) for s in sections),
        "exam_hints": sum(len(s.get("exam_hints") or []) for s in sections),
        "pdf": "pdf" in files,
        "questions": len(_quiz(ctx).get("questions", [])) if "quiz" in files else 0,
    }
    log.info("export: %s", ", ".join(f"{k}={v}" for k, v in files.items()))

    result = {"files": files, "stats": stats}
    ctx.cache.save("export", result)
    return result
