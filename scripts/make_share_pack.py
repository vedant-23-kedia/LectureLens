"""Pack the boards into something a second person can fill in on any laptop.

The Streamlit page is the better tool and it only runs on the machine that
started it. When the typing is being done by somebody else, on their own
computer, what travels is a folder: numbered pictures, a plain text file with
a slot under each, and instructions written for a person who has never seen
this project.

No install, no Python, no network. They edit one text file in Notepad and
send it back, and `read_share_pack.py` puts the answers where the evaluation
reads them.

    .venv/Scripts/python.exe scripts/make_share_pack.py

Pictures are renamed `01` to `18` rather than keeping `board_057_r00`,
because the only thing the typist needs from a filename is which slot it
belongs to.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

log = logging.getLogger("share")

ROOT = Path(__file__).resolve().parent.parent
LABELS = ROOT / "data" / "labels"
BUNDLE = LABELS / "transcription_bundle"
OUT = ROOT / "data" / "share" / "board_typing"

LECTURES = ["Qsp83eML1KU", "_4AKieflbQc", "NeNACi3Ezas"]

INSTRUCTIONS = """HOW TO FILL THIS IN
===================

Thank you - this takes about 45 minutes.

WHAT YOU ARE DOING
------------------
There are 18 lecture slides in the "pictures" folder. For each one, you
copy out the words that are printed on it. That is all.

A computer has already tried to read these slides. Your typing is the
correct answer we compare its attempt against, so what matters is that you
copy EXACTLY what is on the picture - not what it should say.

WHAT TO DO
----------
1. Open the file  ANSWERS.txt  in Notepad (or any text editor).
2. It has 18 numbered sections. Section 1 goes with pictures 01a and 01b.
3. For each section, open the two pictures and type what you see.
4. Save the file when you are done and send it back.

You can stop and come back any time - just save the file.

THE TWO BOXES
-------------
Each section has two boxes, A and B.

   BOX A  goes with picture  01a_computer_saw.png
   BOX B  goes with picture  01b_real_slide.png

They are the same slide at slightly different moments. Usually the words
are the same in both, and then you just type the same thing twice (copy
and paste is fine).

The difference only matters when something is CUT OFF or HIDDEN behind the
teacher:

   In BOX A  - type it cut off, exactly as you see it.
               If the picture shows "pherical mirror", type "pherical mirror".

   In BOX B  - type the whole word.
               If you can tell it is really "spherical mirror", type that.

If both pictures show everything clearly, A and B are identical. That is
normal and expected for most slides.

THE RULES
---------
* Copy the words, do not describe them. "its correct" or "word is cut off"
  is not an answer - the words themselves are.

* Keep spelling mistakes. If the slide says "Centuary", type "Centuary".
  The slides have typos and we need them.

* Type the headings too, and any text in boxes or arrows.

* Ignore: the teacher, the background, logos, and the channel name
  (things like "SURE SHOT SERIES" or an Instagram handle in the corner).

* If part of a slide is impossible to read, just leave that part out and
  write a short note on the NOTE line for that section.

* Line breaks do not matter. One long line is fine.

AN EXAMPLE
----------
For a slide that reads:

      OVERVIEW        GLOBALISATION AND THE INDIAN ECONOMY
      [ What is Globalisation ? ]  -->
          * The process of rapid integration or interconnection
          * More & more goods & services, investments & tech
            between countries

you would type, in BOX A:

      OVERVIEW GLOBALISATION AND THE INDIAN ECONOMY What is Globalisation ?
      The process of rapid integration or interconnection
      More & more goods & services, investments & tech between countries

That is it. Thank you again.
"""

SECTION = """
================================================================
 SECTION {n} of {total}
 Pictures:  {a}
            {b}
================================================================

BOX A - copy the words you can SEE in {a}
-----
{answer_a}
-----

BOX B - the same words, but COMPLETE, from {b}
-----
{answer_b}
-----

NOTE (only if something was impossible to read):
"""


#: Pictures go out as JPEG, not PNG. Full-resolution PNGs made a 45 MB
#: archive, which is past what a phone will send; the same pictures at this
#: width and quality come to about a tenth of that and are no harder to read,
#: and reading them is the entire job.
SHARE_WIDTH = 1600
SHARE_QUALITY = 85


def _publish(source: Path, target: Path) -> None:
    """Copy a picture out at a size that can actually be sent to somebody."""
    import cv2

    image = cv2.imread(str(source))
    if image is None:
        shutil.copy2(source, target.with_suffix(target.suffix))
        return
    if image.shape[1] > SHARE_WIDTH:
        scale = SHARE_WIDTH / image.shape[1]
        image = cv2.resize(image,
                           (SHARE_WIDTH, int(image.shape[0] * scale)),
                           interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(target.with_suffix(".jpg")), image,
                [cv2.IMWRITE_JPEG_QUALITY, SHARE_QUALITY])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    out = Path(args.out)
    pictures = out / "pictures"
    pictures.mkdir(parents=True, exist_ok=True)

    sections, index, manifest = [], 0, []
    for video_id in LECTURES:
        sheet = LABELS / f"board_text_{video_id}.todo.json"
        if not sheet.exists():
            log.warning("no sheet for %s", video_id)
            continue
        store = json.loads(sheet.read_text(encoding="utf-8"))
        for entry in store.get("transcriptions", []):
            index += 1
            tag = f"{index:02d}"
            a_name, b_name = f"{tag}a_computer_saw.jpg", f"{tag}b_real_slide.jpg"

            source = BUNDLE / video_id
            ocr = source / (entry.get("_ocr_input_image") or "")
            slide = source / (entry.get("_slide_image") or "")
            if ocr.exists():
                _publish(ocr, pictures / a_name)
            if slide.exists():
                _publish(slide, pictures / b_name)
            else:
                b_name += "   (missing - use picture A)"

            sections.append(SECTION.format(
                n=index, total=0, a=a_name, b=b_name,
                # Always blank, never pre-filled from what is already in
                # the sheet. A draft to correct is faster than an empty box
                # and it anchors the typist onto somebody else's reading,
                # which is the one thing ground truth must not do - and the
                # answers currently in the economics sheet are the ones that
                # most need replacing.
                answer_a="", answer_b=""))
            manifest.append({"slot": index, "video_id": video_id,
                             "index": entry["index"]})

    total = len(sections)
    body = "".join(s.replace("of {total}".format(total=0), f"of {total}")
                   .replace("SECTION {n} of 0", "")
                   for s in sections)
    body = "".join(s.replace(" of 0\n", f" of {total}\n") for s in sections)

    (out / "ANSWERS.txt").write_text(
        f"ANSWERS - {total} slides to type out\n"
        f"Read HOW_TO_DO_THIS.txt first.\n"
        f"Type between the ----- lines. Save when done.\n"
        + body, encoding="utf-8")
    (out / "HOW_TO_DO_THIS.txt").write_text(INSTRUCTIONS, encoding="utf-8")
    (out / "_manifest.json").write_text(
        json.dumps({"slots": manifest}, indent=1), encoding="utf-8")

    archive = shutil.make_archive(str(out), "zip", root_dir=out)
    log.info("%d slides packed", total)
    log.info("folder : %s", out)
    log.info("zip    : %s (%.1f MB)",
             archive, Path(archive).stat().st_size / 1e6)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
