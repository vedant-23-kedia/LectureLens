"""Does the mathematics actually appear in the exported PDF?

Written because it did not, and because the check that was supposed to catch
that looked at the wrong artefact. The notes were rendered to HTML, the HTML
was screenshotted, the equations were perfect, and the PDF printed from that
same page had every formula reduced to its fraction bars hanging in white
space. MathJax's CHTML output draws a fraction's bar as a CSS border and its
glyphs in a web font; Chromium printed the border and dropped the font.

So this opens the PDF itself and counts **path objects**, which is what an
SVG glyph is once it is drawn. Counting every object did not work: images
dominate the total, and the broken export passed. Paths separate the two
cleanly, because a formula stripped to its fraction bars draws a couple of
rectangles while a formula that rendered draws every stroke of every glyph.

Measured on the physics lecture, 32 formulas:

| | path objects | per formula |
| --- | --- | --- |
| CHTML, glyphs missing | 112 | 3.5 |
| SVG, rendering | 744 | 23.3 |

Run it after an export:

    .venv/Scripts/python.exe scripts/check_pdf_math.py OgbBtDCNELA
    .venv/Scripts/python.exe scripts/check_pdf_math.py --all
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

CACHE = Path(__file__).resolve().parent.parent / "data" / "cache"
LECTURES = ["OgbBtDCNELA", "Qsp83eML1KU", "_4AKieflbQc", "NeNACi3Ezas"]

#: Path objects per formula, below which the formulas are not being drawn.
#: The measured gap is 3.5 (broken) to 23.3 (working), so this sits in the
#: middle of it rather than at either edge.
MIN_PATHS_PER_FORMULA = 10


def count_maths(markdown: str) -> int:
    """Display and inline formulas in the source document."""
    from lecturelens.mathtext import _SPANS

    total = 0
    for _, pattern in _SPANS:
        total += len(pattern.findall(markdown))
    return total


def inspect(video_id: str) -> bool:
    import pypdfium2 as pdfium

    cache = CACHE / video_id
    pdf_path = cache / "notes.pdf"
    md_path = cache / "notes.md"
    if not pdf_path.exists() or not md_path.exists():
        print(f"{video_id}: nothing exported")
        return True

    formulas = count_maths(md_path.read_text(encoding="utf-8"))
    if not formulas:
        print(f"{video_id:14s} no formulas in the notes; nothing to check")
        return True

    document = pdfium.PdfDocument(str(pdf_path))
    paths = sum(1 for page in document for obj in page.get_objects()
                if obj.type == pdfium.raw.FPDF_PAGEOBJ_PATH)

    per_formula = paths / formulas
    ok = per_formula >= MIN_PATHS_PER_FORMULA
    print(f"{video_id:14s} {formulas:3d} formulas, {paths:5d} path objects "
          f"({per_formula:6.1f} each)  "
          f"{'ok' if ok else 'NOT DRAWN - the glyphs are missing'}")
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video_ids", nargs="*")
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()

    targets = LECTURES if args.all else (args.video_ids or [])
    if not targets:
        parser.error("name a video id, or pass --all")

    return 0 if all([inspect(v) for v in targets]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
