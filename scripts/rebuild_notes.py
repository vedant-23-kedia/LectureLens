"""Rebuild the exported documents from cached notes, without re-running the pipeline.

Everything upstream of the export - transcription, OCR, routing, the section
notes themselves - is already cached and already checked. Re-running it to
change how the notes are *presented* would cost hours and would re-roll every
stochastic step, so a second run could differ from the first for reasons
having nothing to do with the change being made.

So this reads `notes.json` and writes the documents again:

    .venv/Scripts/python.exe scripts/rebuild_notes.py OgbBtDCNELA
    .venv/Scripts/python.exe scripts/rebuild_notes.py --all

The study document needs an LLM provider for its topic grouping and its
condensing pass. Without one it still builds, grouping sections into runs and
keeping their notes as written; the log says which happened.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lecturelens.config import load_config, load_env  # noqa: E402

log = logging.getLogger("rebuild")

#: Absolute, because the PDF renderer turns image paths into `file://` URLs
#: and a relative path cannot be expressed as one - the whole render fails
#: with no PDF and a stray .html left behind.
CACHE = (Path(__file__).resolve().parent.parent / "data" / "cache")
LECTURES = ["OgbBtDCNELA", "Qsp83eML1KU", "_4AKieflbQc", "NeNACi3Ezas"]


def rebuild(video_id: str, config, study: bool = True) -> dict:
    from lecturelens.experts.study import build_topics
    from lecturelens.export.markdown_export import build_markdown, write_markdown
    from lecturelens.export.pdf_export import write_pdf
    from lecturelens.export.study_export import build_study_markdown

    cache_dir = CACHE / video_id
    notes = json.loads((cache_dir / "notes.json").read_text(encoding="utf-8"))
    sections = notes["sections"]

    metadata = {}
    meta_path = cache_dir / "metadata.json"
    if meta_path.exists():
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    title = metadata.get("title") or f"Lecture notes - {video_id}"

    written = {}

    # The full record first: it is the thing every claim in the study
    # document is traced back to, so it is never skipped.
    full = build_markdown(
        sections, title=title, video_id=video_id, metadata=metadata,
        include_transcript=True, base_dir=cache_dir, cache_dir=cache_dir)
    written["notes_full.md"] = write_markdown(full, cache_dir / "notes_full.md")

    study_md = None
    if study:
        started = time.time()
        topics = build_topics(sections, config)
        log.info("%s: %d sections -> %d topics in %.0fs",
                 video_id, len(sections), len(topics), time.time() - started)
        study_md = build_study_markdown(
            topics, sections, title=title, video_id=video_id,
            metadata=metadata, base_dir=cache_dir, cache_dir=cache_dir)
        written["notes.md"] = write_markdown(study_md, cache_dir / "notes.md")

    for source, name in ((study_md or full, "notes.pdf"),
                         (full if study_md else None, "notes_full.pdf")):
        if source is None:
            continue
        path = write_pdf(source, cache_dir / name, title=title, base=cache_dir)
        if path:
            written[name] = path

    for name, path in written.items():
        size = Path(path).stat().st_size
        log.info("  %-16s %7.1f KB", name, size / 1024)
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video_ids", nargs="*", default=None)
    parser.add_argument("--all", action="store_true",
                        help="rebuild every lecture in the reference set")
    parser.add_argument("--no-study", action="store_true",
                        help="write only the full record")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for noisy in ("httpx", "urllib3", "matplotlib", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    load_env()
    config = load_config()

    targets = LECTURES if args.all else (args.video_ids or [])
    if not targets:
        parser.error("name a video id, or pass --all")

    for video_id in targets:
        if not (CACHE / video_id / "notes.json").exists():
            log.error("%s: no cached notes", video_id)
            continue
        log.info("=== %s", video_id)
        try:
            rebuild(video_id, config, study=not args.no_study)
        except Exception:
            log.exception("%s failed", video_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
