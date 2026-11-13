#!/usr/bin/env bash
# Re-read every board after a change to the OCR path.
#
# The board readings are the one cache that a change to an expert, a router or
# the text projection invalidates wholesale, and a half-updated cache mixes old
# and new readings in a way the evaluation cannot see. Downstream caches go too,
# because align and fuse are built on these readings.
set -u

PY=.venv/Scripts/python.exe
VIDEOS=(OgbBtDCNELA riXcZT2ICjA fSBg_3qTmwI)

for vid in "${VIDEOS[@]}"; do
  echo "### $vid"
  rm -f "data/cache/$vid/ocr.json" "data/cache/$vid/ocr_correct.json" \
        "data/cache/$vid/align.json" "data/cache/$vid/fuse.json"
  "$PY" -m lecturelens.pipeline "https://www.youtube.com/watch?v=$vid" \
      --stages ocr,ocr_correct,align,fuse 2>&1 \
    | grep -E "stages\.ocr: ocr|aligner: align|stages\.fusion: fuse|Traceback"
done

echo "### done"
