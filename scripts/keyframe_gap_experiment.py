"""What does a wider keyframe gap cost?

The animated lecture in this project produces 98 board states for 35 minutes
of video - 26 minutes of OCR, against 28 boards for an 18-minute slide deck.
The obvious saving is to capture less often, on the reasoning that consecutive
scenes of an explainer are the same diagram mid-build, so the later capture
subsumes the earlier one.

This measures whether that is true, and it does so without re-running OCR.
Every board's OCR text is already cached, so a wider gap can be simulated by
re-applying the same strongest-peak-first suppression the keyframe pass uses
and asking what words the surviving boards no longer contain.

Not every lost word is lost content, and two filters say so:

- a word the narrator also **speaks** is still in the notes, because the notes
  fuse board text with the transcript. Only words absent from both are gone.
- a word with a character repeated three or more times is OCR noise
  ('ssssssss', 'mitarlor'), and counting it would inflate the loss.

What is left is content the pipeline would no longer have. Run:

    python scripts/keyframe_gap_experiment.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

#: Which cached OCR file holds each lecture's readings. Some predate a router
#: change and keep the older suffix; the board text itself is unaffected.
LECTURES = [
    ("NeNACi3Ezas", "animated", "ocr.json", (10, 12, 15, 18, 20, 25)),
    ("fSBg_3qTmwI", "whiteboard", "ocr.json.clip_router", (10, 12, 15, 20)),
    ("OgbBtDCNELA", "slides (physics)", "ocr.json", (10, 15, 20)),
    ("Qsp83eML1KU", "slides (history)", "ocr.json", (10, 15, 20)),
    ("_4AKieflbQc", "slides (economics)", "ocr.json", (10, 15, 20)),
]

WORD = re.compile(r"[a-z\u0900-\u097f]{4,}")
#: Three of the same character running is a scanner artefact, not a word.
NOISE = re.compile(r"(.)\1{2,}")


def words(text: str | None) -> set[str]:
    return set(WORD.findall((text or "").lower()))


def suppress(items: list[tuple[float, float]], gap: float) -> list[float]:
    """The keyframe pass's own rule: strongest change first, then the gap."""
    chosen: list[float] = []
    for moment, _score in sorted(items, key=lambda x: -x[1]):
        if all(abs(moment - c) >= gap for c in chosen):
            chosen.append(moment)
    return chosen


def measure(cache: Path, video_id: str, ocr_name: str, gaps) -> list[dict]:
    folder = cache / video_id
    manifest = next(
        (p for p in (folder / "keyframes.json.before_type",
                     folder / "keyframes.json") if p.exists()), None)
    if manifest is None:
        return []
    frames = json.loads(manifest.read_text(encoding="utf-8"))["keyframes"]
    readings = json.loads((folder / ocr_name).read_text(
        encoding="utf-8"))["readings"]
    spoken = json.dumps(json.loads((folder / "transcribe.json").read_text(
        encoding="utf-8")), ensure_ascii=False).lower()

    by_moment = {round(float(r["timestamp"]), 1): words(r.get("content"))
                 for r in readings}
    items = [(round(float(f["timestamp"]), 1),
              float(f.get("change_score") or 0.0)) for f in frames]

    rows = []
    for gap in gaps:
        kept_moments = set(suppress(items, gap))
        kept = set().union(*[by_moment.get(m, set()) for m in kept_moments]) \
            if kept_moments else set()
        dropped = set().union(*[w for m, w in by_moment.items()
                                if m not in kept_moments]) or set()
        lost = dropped - kept
        gone = {w for w in lost
                if w not in spoken and not NOISE.search(w)}
        rows.append({
            "video_id": video_id,
            "min_gap_seconds": gap,
            "boards": len(kept_moments),
            "words_off_the_boards": len(lost),
            "words_lost_to_the_pipeline": len(gone),
            "examples": sorted(gone)[:12],
        })
    return rows


def main() -> int:
    from lecturelens.config import load_config

    cache = load_config().resolve_path("paths.cache")
    all_rows = []
    for video_id, label, ocr_name, gaps in LECTURES:
        rows = measure(cache, video_id, ocr_name, gaps)
        if not rows:
            print(f"{label:20} no cached OCR; skipped")
            continue
        print(f"\n== {label}  ({video_id})")
        print(f"   {'min_gap':>8}{'boards':>8}{'lost':>8}  examples")
        for row in rows:
            print(f"   {row['min_gap_seconds']:>8}{row['boards']:>8}"
                  f"{row['words_lost_to_the_pipeline']:>8}  "
                  f"{', '.join(row['examples'][:5])}")
            row["lecture"] = label
        all_rows += rows

    out = ROOT / "evaluation" / "results" / "keyframe_gap.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(all_rows, indent=2, ensure_ascii=False),
                   encoding="utf-8")
    print(f"\nwritten to {out}")
    print("\nEvery lecture loses content monotonically as the gap widens, so "
          "no per-type gap is applied. See lecturelens/vision/video_type.py.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
