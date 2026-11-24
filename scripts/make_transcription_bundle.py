"""Prepare board frames for hand transcription, with both references.

The brief asks for CER on about thirty transcribed board frames. Thirteen
exist, all from one lecture, which makes the OCR number a claim about one
slide deck rather than about the reader.

This picks the boards worth transcribing from the lectures that have none and
writes, for each, **two images**:

- `*_ocr_input.png`, the preprocessed board - what the readers were actually
  given, inverted and contrast-stretched and with the lecturer removed;
- `*_slide.png`, the cleanest original frame of the same board state, chosen
  the way figures are now chosen: the frame where a person covers least of
  it. This is what the slide really says.

Two images because the labels need two fields, and that turned out to matter
more than it sounds. The existing transcriptions record the text *visible in
the preprocessed image*, which is right for judging the reader - it keeps
cropping and occlusion losses out of the reader's score. It is the wrong
reference for the correction stage, whose entire job is restoring characters
the image lost: on board 9 of the physics lecture the lecturer covers the
start of three lines, so the image shows `ocal length`, the transcription
says `ocal length`, and correcting it to `focal length` from what the
lecturer said scores as an error. Every success is penalised.

So `text` is what you can see in the OCR input, and `slide_text` is what the
slide says. Filling in the second is what makes the correction stage
measurable at all.

    .venv/Scripts/python.exe scripts/make_transcription_bundle.py --all

Nothing is pre-filled from OCR. A draft to correct is faster than a blank
page and it anchors the annotator onto the machine's reading, which is the
one thing ground truth must not do.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

log = logging.getLogger("bundle")

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "cache"
LABELS = ROOT / "data" / "labels"
BUNDLE = LABELS / "transcription_bundle"

#: Lectures with no transcriptions yet, and how many boards to take from each.
#: Six apiece takes the total from 13 to 31, which is the brief's ~30, and
#: spreads it over four lectures instead of one.
TARGETS = {"Qsp83eML1KU": 6, "_4AKieflbQc": 6, "NeNACi3Ezas": 6}

#: A board worth transcribing has real text on it. Measured as characters of
#: routed text content, so an all-diagram board is not sent to be typed out.
MIN_TEXT_CHARS = 80

#: And not too much of it. Ranking by character count alone put a 1537-
#: character curriculum table first in the economics lecture - the densest
#: board in the set, ten minutes of typing on its own, and the first thing
#: the annotator would have seen. A board over this is a syllabus dump
#: rather than a slide, and CER does not need one to be stable.
MAX_TEXT_CHARS = 700


def text_boards(video_id: str) -> list[dict]:
    """Boards carrying enough text to be worth transcribing, richest first."""
    readings = json.loads((CACHE / video_id / "ocr_correct.json").read_text(
        encoding="utf-8"))["readings"]
    rows = []
    for reading in readings:
        text = str(reading.get("text_content") or "")
        if MIN_TEXT_CHARS <= len(text.strip()) <= MAX_TEXT_CHARS:
            rows.append({"index": int(reading["index"]),
                         "timestamp": float(reading["timestamp"]),
                         "chars": len(text.strip())})
    return sorted(rows, key=lambda r: -r["chars"])


def spread(rows: list[dict], count: int) -> list[dict]:
    """`count` boards from across the lecture, not `count` from one minute.

    The richest boards cluster: a slide deck leaves one dense slide up for
    half a minute and it is captured several times. Taking the top N by
    character count would transcribe the same slide repeatedly.
    """
    chosen: list[dict] = []
    for row in rows:
        if len(chosen) >= count:
            break
        if all(abs(row["timestamp"] - c["timestamp"]) > 20.0 for c in chosen):
            chosen.append(row)
    return sorted(chosen, key=lambda r: r["timestamp"])


def write_images(video_id: str, boards: list[dict]) -> list[dict]:
    """Both images per board. Returns the entries for the skeleton."""
    import cv2

    from lecturelens.vision.source_crop import FigureSource, clean_crop

    cache_dir = CACHE / video_id
    out_dir = BUNDLE / video_id
    out_dir.mkdir(parents=True, exist_ok=True)

    preprocessed = {int(b["index"]): b for b in json.loads(
        (cache_dir / "board_preprocess.json").read_text(
            encoding="utf-8"))["boards"]}
    source = FigureSource(cache_dir)
    source._load()

    entries = []
    for board in boards:
        record = preprocessed.get(board["index"])
        if record is None:
            continue
        name = f"board_{board['index']:03d}"

        ocr_input = out_dir / f"{name}_ocr_input.png"
        image = cv2.imread(str(record["path"]))
        if image is not None:
            cv2.imwrite(str(ocr_input), image)

        slide = out_dir / f"{name}_slide.png"
        made_slide = False
        if source._video:
            # The whole board, mapped back to the frame: box (0,0)-final_shape
            # is the entire preprocessed image, so this returns the full
            # original frame of the least-occluded moment.
            height, width = record["final_shape"]
            crop = clean_crop(source._video, record, [0, 0, width, height],
                              model_path=source.model_path)
            if crop is not None:
                made_slide = bool(cv2.imwrite(str(slide), crop))

        entries.append({
            "index": board["index"],
            "timestamp": board["timestamp"],
            "text": "",
            "slide_text": "",
            "partial": False,
            "note": "",
            "_ocr_input_image": ocr_input.name,
            "_slide_image": slide.name if made_slide else None,
        })
        log.info("  board %3d @%6.0fs  %s%s", board["index"],
                 board["timestamp"], ocr_input.name,
                 "" if made_slide else "  (no clean frame found)")
    return entries


SKELETON_COMMENT = (
    "Hand transcriptions for CER/WER. TWO fields, and they are different "
    "things.\n\n"
    "`text` - what you can READ IN THE *_ocr_input.png IMAGE, exactly as it "
    "appears there. Where the crop or the lecturer cut a character off, cut "
    "it off here too ('pherical' if that is what the image shows). This "
    "scores the reader and keeps Phase 2's cropping losses out of it.\n\n"
    "`slide_text` - what the slide ACTUALLY SAYS, from the *_slide.png "
    "image, with clipped words whole. This is the only reference that can "
    "judge the correction stage, whose job is restoring exactly those "
    "characters: scored against `text` alone, every successful repair counts "
    "as an error.\n\n"
    "Where nothing is clipped or hidden the two are identical, and you can "
    "copy one into the other. Set `partial` true and say why in `note` when "
    "part of a board is too obscured to read; omit what you cannot read "
    "rather than guessing it. Follow the region reading order the frame "
    "roll-up uses: columns left to right, blocks top to bottom. Include the "
    "presenter's handle if it is on the slide, since OCR reads it."
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video_ids", nargs="*")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--count", type=int, default=0,
                        help="boards per lecture (default: see TARGETS)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    targets = (TARGETS if args.all else
               {v: args.count or TARGETS.get(v, 6) for v in args.video_ids})
    if not targets:
        parser.error("name a video id, or pass --all")

    for video_id, count in targets.items():
        if not (CACHE / video_id / "ocr_correct.json").exists():
            log.error("%s: not processed yet", video_id)
            continue
        log.info("=== %s", video_id)
        boards = spread(text_boards(video_id), count)
        entries = write_images(video_id, boards)
        if not entries:
            continue
        out = LABELS / f"board_text_{video_id}.todo.json"
        # Anything already typed survives a regeneration. Rewriting the
        # skeleton to pick up a fix to the *images* must not throw away an
        # hour of somebody's reading, and the first version of this would
        # have done exactly that.
        if out.exists():
            try:
                previous = json.loads(out.read_text(encoding="utf-8"))
                kept = {int(e["index"]): e
                        for e in previous.get("transcriptions", [])}
            except (ValueError, OSError, KeyError, TypeError):
                kept = {}
            carried = 0
            for entry in entries:
                before = kept.get(entry["index"])
                if not before:
                    continue
                for field in ("text", "slide_text", "partial", "note"):
                    if before.get(field):
                        entry[field] = before[field]
                        carried += 1
            if carried:
                log.info("  kept %d answer(s) already typed", carried)

        out.write_text(json.dumps({
            "_comment": SKELETON_COMMENT,
            "video_id": video_id,
            "transcriptions": entries,
        }, indent=1), encoding="utf-8")
        log.info("  skeleton: %s", out)
        log.info("  images  : %s", BUNDLE / video_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
