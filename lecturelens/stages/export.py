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


def _title(ctx, metadata: dict) -> str:
    title = (metadata or {}).get("title")
    return title or f"Lecture notes - {ctx.cache.video_id}"


def _study_document(ctx, sections, title, video_id, metadata, out_dir):
    """The topic-organised document, or (None, []) if it cannot be built.

    A failure here must not cost the run its notes, so every path returns
    None and lets the caller fall back to the full record.
    """
    if not ctx.config.get("export.study_notes", True):
        return None, []

    from lecturelens.experts.study import build_topics
    from lecturelens.export.study_export import build_study_markdown

    config = ctx.config
    try:
        from lecturelens.llm_client import available
        if not available(config):
            log.info("export: no LLM provider, topics will be grouped by runs")
    except Exception:
        pass

    try:
        topics = build_topics(sections, config)
    except Exception as exc:
        log.warning("export: the study document could not be built (%s); "
                    "the full notes still stand", exc)
        return None, []
    if not topics:
        return None, []

    markdown = build_study_markdown(
        topics, sections, title=title, video_id=video_id, metadata=metadata,
        base_dir=out_dir, cache_dir=Path(ctx.cache.dir),
    )
    return markdown, topics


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
        # Figures are written relative to where notes.md lands, so the file
        # still resolves them once it is moved or shared - the normal fate of
        # exported notes, and what an absolute D:\ path breaks.
        base_dir=out_dir,
        cache_dir=Path(ctx.cache.dir),
    )
    # The full record keeps its timestamps, transcripts and per-section
    # headings. It is no longer the document a reader is handed, but it is
    # what every claim in that document can be traced back to, so it is
    # still written every time.
    md_path = write_markdown(markdown, out_dir / "notes_full.md")

    files = {"markdown_full": str(md_path)}

    study_md, topics = _study_document(
        ctx, sections, title, video_id, metadata, out_dir)
    if study_md:
        files["markdown"] = str(write_markdown(study_md, out_dir / "notes.md"))

    if not study_md:
        # Without it there is still a document to hand over, and it must
        # carry the name a reader looks for.
        files["markdown"] = str(write_markdown(markdown, out_dir / "notes.md"))

    if ctx.config.get("export.pdf", True):
        # The study document is the deliverable, so it is the one that gets
        # the name a reader will open; the full record keeps the long name.
        wanted = [(study_md or markdown, "notes.pdf", "pdf")]
        if study_md:
            wanted.append((markdown, "notes_full.pdf", "pdf_full"))
        for source, name, key in wanted:
            if not source:
                continue
            pdf_path = write_pdf(source, out_dir / name, title=title,
                                 base=Path(ctx.cache.dir))
            if pdf_path:
                files[key] = str(pdf_path)
            else:
                files[f"html_{key}"] = str(out_dir / name.replace(".pdf", ".html"))

    stats = {
        "sections": len(sections),
        "topics": len(topics),
        "characters": len(study_md or markdown),
        "characters_full": len(markdown),
        "equations": sum(len(s.get("equations") or []) for s in sections),
        "diagrams": sum(len(s.get("diagrams") or []) for s in sections),
        "exam_hints": sum(len(s.get("exam_hints") or []) for s in sections),
        "pdf": "pdf" in files,
    }
    log.info("export: %s", ", ".join(f"{k}={v}" for k, v in files.items()))

    result = {"files": files, "stats": stats}
    ctx.cache.save("export", result)
    return result
