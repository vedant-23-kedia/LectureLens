"""Which formulas in the notes does the lecture never actually state?

Run over a lecture's cached notes, with no model calls:

    python scripts/check_formula_groundedness.py data/cache/OgbBtDCNELA

**Read the flags, do not trust them.** Measured on that physics lecture the
check fires on 7 sections of 12, and most of those are wrong: the lecturer
does state the formula, in words that do not canonicalise to the same string -
"sin i over sin r" against \frac{\sin i}{\sin r}. It is a reviewing aid,
not a quality metric, and it is deliberately not surfaced to a reader.

It exists because one real error got through. A board headed "Lens Formula &
Magnification" whose formulas all OCR'd to noise left the summariser with a
heading and nothing under it, and it supplied the mirror formula for a lens -
1/f = 1/v + 1/u, a sign error a student would have revised from. That is now
prevented upstream, by keeping unreadable formulas out of the prompt, which is
the fix that worked. This is the net underneath it.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, r"D:\NLP project")
from lecturelens.latex_quality import unattested_relations

folder = Path(sys.argv[1] if len(sys.argv) > 1
              else r"D:\NLP project\data\cache\OgbBtDCNELA")
notes = json.loads((folder / "notes.json").read_text(encoding="utf-8"))

flagged_sections = 0
total_flags = 0
for section in notes["sections"]:
    spoken = " ".join(section.get("explained") or [])
    board = " ".join(str(i["content"])
                     for i in (section.get("board_text") or []))
    equations = " ".join(str(e.get("content") or "")
                         for e in (section.get("equations") or []))
    flags = unattested_relations(section.get("summary") or "",
                                 f"{spoken} {board} {equations}")
    if flags:
        flagged_sections += 1
        total_flags += len(flags)
        print(f"section {section['index']:2d}: {flags}")

print()
print(f"{flagged_sections} of {len(notes['sections'])} sections flagged, "
      f"{total_flags} relation(s) in all")
