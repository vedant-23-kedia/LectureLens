#!/usr/bin/env bash
# Re-run the board branch and all of Phase 3 on every reference lecture.
#
# Board preprocessing changed (the lecturer patch is feathered now) and region
# segmentation is new, so the Phase 2 and Phase 3 caches are stale. Clearing
# them is deliberate: a half-updated cache silently mixes old frame-level
# readings with new region-level ones, which is worse than recomputing.
#
# Each lecture's cache is cleared immediately before that lecture runs, not all
# up front, so a stale result written while this script is already running is
# still discarded rather than kept.
set -u

PY=.venv/Scripts/python.exe

VIDEOS=(
  "OgbBtDCNELA"   # Ray Optics rapid revision - printed slide deck
  "riXcZT2ICjA"   # Khan Academy limits - dark digital board, graphs
  "fSBg_3qTmwI"   # van Biezen calculus - handwritten whiteboard, two columns
)

run_stages() {
  "$PY" -m lecturelens.pipeline "$1" --stages "$2" 2>&1 \
    | grep -vE "^\[download\]|it/s\]|b/s\]|^\s*$"
}

for vid in "${VIDEOS[@]}"; do
  url="https://www.youtube.com/watch?v=$vid"
  echo ""
  echo "############ $vid ############"

  rm -f  "data/cache/$vid/board_preprocess.json" \
         "data/cache/$vid/board_route.json" \
         "data/cache/$vid/ocr.json" \
         "data/cache/$vid/ocr_correct.json"
  rm -rf "data/cache/$vid/boards" "data/cache/$vid/regions"

  # Audio first: OCR correction needs the cleaned transcript. Already-cached
  # lectures no-op here.
  run_stages "$url" ingest,transcribe,clean,segment
  run_stages "$url" keyframes,board_preprocess
  run_stages "$url" board_route,ocr,ocr_correct
done

echo ""
echo "=== all lectures done ==="
