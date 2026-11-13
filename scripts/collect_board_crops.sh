#!/usr/bin/env bash
# Grow the board-crop dataset for training router v2.
#
# Only keyframes -> board_preprocess -> board_route run here. The router's
# training set is crops plus the teacher's scores, and none of that needs OCR -
# which is the expensive part, minutes per board on CPU. Skipping it means a
# lecture contributes training data for the price of a download and one CLIP
# pass per region.
#
# These lectures are not scored end to end and have no hand transcriptions;
# they exist to make the router's training set big enough to be worth training
# on. The three reference lectures remain the ones Phase 3 is measured against.
set -u

PY=.venv/Scripts/python.exe

VIDEOS=(
  "DHG61XPuWyk"   # Khan Academy, blackbody radiation - dark digital board
  "HOvkvbPzSo8"   # B.Sc chemistry, reaction mechanisms - board work
  "xTqvsuIx5UE"   # ICSE class 11 chemistry - short, mixed slides
)

for vid in "${VIDEOS[@]}"; do
  url="https://www.youtube.com/watch?v=$vid"
  echo ""
  echo "############ $vid ############"
  rm -f  "data/cache/$vid/board_preprocess.json" "data/cache/$vid/board_route.json"
  rm -rf "data/cache/$vid/boards" "data/cache/$vid/regions"

  "$PY" -m lecturelens.pipeline "$url" --stages keyframes,board_preprocess 2>&1 \
    | grep -vE "^\[download\]|it/s\]|b/s\]|^\s*$"
  "$PY" -m lecturelens.pipeline "$url" --stages board_route 2>&1 \
    | grep -vE "^\[download\]|it/s\]|b/s\]|^\s*$"
done

echo ""
echo "=== crop collection done ==="
