"""Read a filled-in ANSWERS.txt back into the transcription sheets.

The other half of `make_share_pack.py`. Whoever did the typing sends back one
text file; this puts each answer where `evaluate_ocr` will find it, using the
manifest written when the pack was made so the numbered slots map back to the
right lecture and board.

    .venv/Scripts/python.exe scripts/read_share_pack.py path/to/ANSWERS.txt

Nothing is written until the whole file has parsed, and a slot left blank is
left blank rather than written as an empty string - a blank reference scores
a perfect reading as 100% error, so a half-finished file must not be able to
half-promote itself.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lecturelens.labeling_support import (                      # noqa: E402
    load_transcriptions,
    put_transcription,
    save_transcriptions,
    transcription_progress,
)

log = logging.getLogger("read")

ROOT = Path(__file__).resolve().parent.parent
LABELS = ROOT / "data" / "labels"

_SECTION = re.compile(r"^\s*SECTION\s+(\d+)\s+of\s+\d+", re.M)
_BOX = re.compile(
    r"^BOX\s+([AB]).*?\n-{3,}\n(?P<body>.*?)\n-{3,}\s*$",
    re.M | re.S)
_NOTE = re.compile(r"^NOTE[^\n:]*:(?P<body>.*?)(?=\n=|\Z)", re.M | re.S)


def parse(text: str) -> dict[int, dict]:
    """-> {slot number: {"text", "slide_text", "note"}}."""
    starts = [(int(m.group(1)), m.start()) for m in _SECTION.finditer(text)]
    answers: dict[int, dict] = {}
    for i, (slot, start) in enumerate(starts):
        end = starts[i + 1][1] if i + 1 < len(starts) else len(text)
        chunk = text[start:end]
        boxes = {m.group(1): m.group("body").strip()
                 for m in _BOX.finditer(chunk)}
        note = _NOTE.search(chunk)
        answers[slot] = {
            "text": boxes.get("A", ""),
            "slide_text": boxes.get("B", ""),
            "note": (note.group("body").strip() if note else ""),
        }
    return answers


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("answers", help="the filled-in ANSWERS.txt")
    parser.add_argument("--manifest", default="")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    answers_path = Path(args.answers)
    if not answers_path.exists():
        log.error("no such file: %s", answers_path)
        return 1
    manifest_path = Path(args.manifest) if args.manifest else (
        answers_path.parent / "_manifest.json")
    if not manifest_path.exists():
        log.error("no manifest beside the answers (%s). It is written when "
                  "the pack is made and says which slot is which board.",
                  manifest_path)
        return 1

    slots = {int(s["slot"]): s for s in
             json.loads(manifest_path.read_text(encoding="utf-8"))["slots"]}
    answers = parse(answers_path.read_text(encoding="utf-8", errors="replace"))
    log.info("%d section(s) found in the file", len(answers))

    filled = {n: a for n, a in answers.items()
              if a["text"].strip() and a["slide_text"].strip()}
    half = {n for n, a in answers.items()
            if (a["text"].strip() or a["slide_text"].strip()) and n not in filled}
    log.info("%d complete, %d with only one box filled, %d blank",
             len(filled), len(half), len(answers) - len(filled) - len(half))
    if half:
        log.warning("only one box filled in section(s): %s",
                    ", ".join(str(n) for n in sorted(half)))

    by_lecture: dict[str, dict[int, dict]] = {}
    for slot, answer in filled.items():
        where = slots.get(slot)
        if not where:
            log.warning("section %d is not in the manifest; skipped", slot)
            continue
        by_lecture.setdefault(where["video_id"], {})[where["index"]] = answer

    for video_id, entries in sorted(by_lecture.items()):
        sheet = LABELS / f"board_text_{video_id}.todo.json"
        store = load_transcriptions(sheet)
        for index, answer in entries.items():
            put_transcription(store, index, answer["text"],
                              answer["slide_text"], bool(answer["note"]),
                              answer["note"])
        done, total = transcription_progress(store)
        if args.dry_run:
            log.info("%s: would be %d of %d done", video_id, done, total)
            continue
        save_transcriptions(sheet, store)
        log.info("%s: %d of %d done -> %s", video_id, done, total, sheet.name)

    if not args.dry_run and by_lecture:
        log.info("\nNow check them in the page, then press Finish:")
        log.info("  .venv/Scripts/python.exe -m streamlit run app/transcribe_app.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
