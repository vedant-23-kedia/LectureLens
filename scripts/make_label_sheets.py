"""Lay region crops out on contact sheets for fast labelling.

The Streamlit tool in app/labeling_app.py shows one crop at a time, which is
the right shape for careful work on a few hundred crops. This is the other
shape: a grid of numbered crops on one page, for assigning the held-out gold
labels in a handful of passes rather than a few hundred clicks.

Sampling is stratified by the teacher's label, so a class the teacher rarely
predicts still appears in the gold set. Without that, a test set drawn
uniformly from a slide deck would be almost entirely printed text and would
say nothing about how the router handles equations.

    python scripts/make_label_sheets.py --per-sheet 24 --sample 120
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lecturelens.routers.train_board_router import MANIFEST, read_manifest  # noqa: E402

CELL_W, CELL_H = 420, 300
MARGIN = 34


def stratified_sample(rows, total: int, seed: int = 0):
    """Take `total` crops spread as evenly as possible across teacher labels."""
    random.seed(seed)
    by_label: dict[str, list] = {}
    for row in rows:
        by_label.setdefault(row.teacher_label, []).append(row)
    for bucket in by_label.values():
        random.shuffle(bucket)

    picked: list = []
    labels = sorted(by_label)
    while len(picked) < total and any(by_label[label] for label in labels):
        for label in labels:
            if by_label[label] and len(picked) < total:
                picked.append(by_label[label].pop())
    return picked


def draw_sheet(rows, columns: int, numbers: list[int]) -> np.ndarray:
    """One contact sheet: numbered crops on a grid, letterboxed not stretched."""
    count = len(rows)
    grid_rows = (count + columns - 1) // columns
    sheet = np.full(
        (grid_rows * (CELL_H + MARGIN) + MARGIN,
         columns * (CELL_W + MARGIN) + MARGIN, 3),
        230, np.uint8,
    )

    for position, (row, number) in enumerate(zip(rows, numbers)):
        image = cv2.imread(row.path)
        if image is None:
            continue
        h, w = image.shape[:2]
        # Letterbox: stretching a crop changes its aspect ratio, which is one
        # of the cues being judged.
        scale = min(CELL_W / w, (CELL_H - 26) / h)
        resized = cv2.resize(
            image, (max(1, int(w * scale)), max(1, int(h * scale))),
            interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC,
        )

        grid_y, grid_x = divmod(position, columns)
        x0 = MARGIN + grid_x * (CELL_W + MARGIN)
        y0 = MARGIN + grid_y * (CELL_H + MARGIN)

        cv2.rectangle(sheet, (x0 - 3, y0 - 3), (x0 + CELL_W + 3, y0 + CELL_H + 3),
                      (120, 120, 120), 2)
        cv2.putText(sheet, f"#{number}", (x0 + 4, y0 + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 200), 2)

        paste_y = y0 + 26
        sheet[paste_y:paste_y + resized.shape[0], x0:x0 + resized.shape[1]] = resized
    return sheet


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=str(MANIFEST))
    parser.add_argument("--out", required=True, help="directory for the sheets")
    parser.add_argument("--sample", type=int, default=120,
                        help="how many crops to put on sheets (0 = all)")
    parser.add_argument("--per-sheet", type=int, default=24)
    parser.add_argument("--columns", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    rows = read_manifest(args.manifest)
    if not rows:
        raise SystemExit(f"no crops in {args.manifest}")

    chosen = rows if args.sample in (0, None) else stratified_sample(
        rows, min(args.sample, len(rows)), seed=args.seed
    )
    # Stable order so a sheet's numbering never shifts between runs.
    chosen.sort(key=lambda r: (r.video_id, r.board, r.order))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    index = []
    for start in range(0, len(chosen), args.per_sheet):
        batch = chosen[start:start + args.per_sheet]
        numbers = list(range(start, start + len(batch)))
        sheet = draw_sheet(batch, args.columns, numbers)
        path = out / f"sheet_{start // args.per_sheet:02d}.png"
        cv2.imwrite(str(path), sheet)
        for number, row in zip(numbers, batch):
            index.append({
                "n": number, "path": row.path, "video_id": row.video_id,
                "board": row.board, "order": row.order,
                "teacher_label": row.teacher_label,
                "teacher_confidence": round(row.teacher_confidence, 3),
            })
        print(f"{path}  ({len(batch)} crops, #{numbers[0]}-#{numbers[-1]})")

    index_path = out / "index.json"
    index_path.write_text(json.dumps(index, indent=1), encoding="utf-8")
    print(f"{index_path}  ({len(index)} crops)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
