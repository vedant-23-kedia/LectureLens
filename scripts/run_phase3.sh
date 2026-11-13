#!/usr/bin/env bash
# Re-run the board branch and all of Phase 3 on every reference lecture.
#
# Board preprocessing changed (the lecturer patch is feathered now) and region
# segmentation is new, so the Phase 2 and Phase 3 caches are stale. Clearing
# them is deliberate: a half-updated cache silently mixes old frame-level
# readings with new region-level ones, which is worse than recomputing.
set -u

PY=.venv/Scripts/python.exe

VIDEOS=(
  "OgbBtDCNELA"   # Ray Optics rapid revision - printed slide deck
  "fSBg_3qTmwI"   # van Biezen calculus - handwritten whiteboard, two columns
  "riXcZT2ICjA"   # Khan Academy limits - dark digital board, graphs
)

for vid in "${VIDEOS[@]}"; do
  echo "=== $vid: clearing stale phase 2/3 cache ==="
  rm -f  "data/cache/$vid/board_preprocess.json" \
         "data/cache/$vid/board_route.json" \
         "data/cache/$vid/ocr.json" \
         "data/cache/$vid/ocr_correct.json"
  rm -rf "data/cache/$vid/boards" "data/cache/$vid/regions"
done

for vid in "${VIDEOS[@]}"; do
  url="https://www.youtube.com/watch?v=$vid"
  echo ""
  echo "############ $vid ############"
  # Audio first: OCR correction needs the cleaned transcript, and the earlier
  # stages are cached so this is a no-op for lectures already processed.
  "$PY" -m lecturelens.pipeline "$url" \
      --stages ingest,transcribe,clean,segment 2>&1 | grep -vE "^\[download\]|it/s\]|b/s\]"
  "$PY" -m lecturelens.pipeline "$url" \
      --stages keyframes,board_preprocess 2>&1 | grep -vE "^\[download\]|it/s\]|b/s\]"
  "$PY" -m lecturelens.pipeline "$url" \
      --stages board_route,ocr,ocr_correct 2>&1 | grep -vE "^\[download\]|it/s\]|b/s\]"
done

echo ""
echo "=== all lectures done ==="
