"""Reproduce every Phase 3 number, and write the tables the report needs.

    python scripts/inspect_phase3.py                 # all cached lectures
    python scripts/inspect_phase3.py OgbBtDCNELA     # one lecture
    python scripts/inspect_phase3.py --no-write      # print only

Three questions, each answered against hand-labelled ground truth:

1. **Does the router send each board to the right expert?** Accuracy, per-class
   precision/recall/F1 and a confusion matrix, at frame level and - the point
   of region segmentation - at region level, for v1 (CLIP zero-shot) and v2
   (fine-tuned MobileNetV3) side by side.
2. **Does transcript-guided correction improve the OCR?** CER and WER over the
   same frames before and after correction, plus how many boards it helped and
   how many it harmed, because an aggregate can hide damage.
3. **What does the segmentation actually produce?** Regions per board, columns
   found, and how often the frame-level and region-level labels disagree.

Everything is read from the cache, so this script never runs a model and the
numbers are exactly the ones the pipeline produced.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lecturelens.config import load_config                           # noqa: E402
from lecturelens.evaluation.eval_ocr import evaluate_ocr             # noqa: E402
from lecturelens.evaluation.eval_ocr import report as ocr_report     # noqa: E402
from lecturelens.evaluation.eval_routers import (                    # noqa: E402
    evaluate_board_router,
    report as router_report,
    score_router,
)
from lecturelens.schema import format_timestamp                      # noqa: E402

LABELS = ["printed", "handwriting", "equation", "diagram"]


def load(cache_dir: Path, name: str):
    path = cache_dir / f"{name}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def section(title: str) -> str:
    return f"\n{title}\n{'=' * len(title)}"


# ------------------------------------------------------------------- layout

def layout_report(routes: list[dict]) -> str:
    lines = [section("BOARD LAYOUT")]
    lines.append(f"  {'board':>6}{'time':>9}{'regions':>9}{'cols':>6}"
                 f"  {'frame label':<14}{'region roll-up':<16}")
    total_regions = 0
    disagreements = 0
    for route in routes:
        regions = route.get("regions", [])
        total_regions += len(regions)
        columns = len({r["column"] for r in regions}) if regions else 0
        rollup = route.get("rollup_label", "")
        flag = "" if rollup == route["label"] else "  <- differs"
        if flag:
            disagreements += 1
        lines.append(
            f"  {route['index']:>6}{format_timestamp(route['timestamp']):>9}"
            f"{len(regions):>9}{columns:>6}  {route['label']:<14}{rollup:<16}{flag}"
        )
    boards = len(routes) or 1
    lines.append("")
    lines.append(
        f"  {total_regions} region(s) over {len(routes)} board(s) "
        f"({total_regions / boards:.1f} per board); "
        f"frame and roll-up labels differ on {disagreements}"
    )
    return "\n".join(lines)


def region_class_table(routes: list[dict]) -> str:
    counts: dict[str, int] = {}
    frame_counts: dict[str, int] = {}
    for route in routes:
        frame_counts[route["label"]] = frame_counts.get(route["label"], 0) + 1
        for region in route.get("regions", []):
            counts[region["label"]] = counts.get(region["label"], 0) + 1

    lines = [section("WHAT THE ROUTER SEES")]
    lines.append(f"  {'class':<14}{'frames':>8}{'regions':>9}")
    for label in LABELS:
        lines.append(f"  {label:<14}{frame_counts.get(label, 0):>8}"
                     f"{counts.get(label, 0):>9}")
    used_frame = sum(1 for label in LABELS if frame_counts.get(label))
    used_region = sum(1 for label in LABELS if counts.get(label))
    lines.append("")
    lines.append(
        f"  classes exercised: {used_frame}/4 at frame level, "
        f"{used_region}/4 at region level"
    )
    return "\n".join(lines)


# ------------------------------------------------------------------- routing

def region_router_report(routes: list[dict], gold_path: Path) -> str:
    """Score region-level routing against the hand-labelled crops."""
    if not gold_path.exists():
        return (section("REGION ROUTER vs GOLD")
                + f"\n  no gold crop labels at {gold_path}; skipped")

    data = json.loads(gold_path.read_text(encoding="utf-8"))
    entries = data["labels"] if isinstance(data, dict) else data
    gold = {
        str(Path(e["path"]).as_posix()): e["label"]
        for e in entries if e.get("label") in LABELS
    }

    truth, predicted, items = [], [], []
    for route in routes:
        for region in route.get("regions", []):
            key = str(Path(region["path"]).as_posix()) if region.get("path") else None
            if key not in gold:
                continue
            truth.append(gold[key])
            predicted.append(region["label"])
            items.append({
                "index": route["index"], "timestamp": route["timestamp"],
                "note": f"region {region['order']}",
            })

    if not truth:
        return (section("REGION ROUTER vs GOLD")
                + "\n  no gold crops from this lecture; skipped")
    score = score_router(truth, predicted, labels=LABELS, items=items)
    return section("REGION ROUTER vs GOLD") + "\n" + router_report(
        score, f"CLIP zero-shot, region level ({len(truth)} crops)"
    )


def frame_router_report(cache_dir: Path, labels_dir: Path, video_id: str) -> str:
    gold = labels_dir / f"board_labels_{video_id}.json"
    routes_path = cache_dir / "board_route.json"
    if not gold.exists():
        return (section("FRAME ROUTER vs GOLD")
                + f"\n  no gold frame labels at {gold}; skipped")

    out = [section("FRAME ROUTER vs GOLD")]
    for content_only in (False, True):
        try:
            score = evaluate_board_router(gold, routes_path, content_only=content_only)
        except (KeyError, ValueError) as exc:
            out.append(f"  could not score: {exc}")
            continue
        subset = "content frames only" if content_only else "all frames"
        out.append(router_report(score, f"whole-frame CLIP, {subset}"))
        out.append("")
    return "\n".join(out)


# ----------------------------------------------------------------------- OCR

def ocr_section(cache_dir: Path, labels_dir: Path, video_id: str) -> str:
    gold = labels_dir / f"board_text_{video_id}.json"
    readings = cache_dir / "ocr_correct.json"
    if not gold.exists():
        return (section("OCR: CER/WER BEFORE vs AFTER CORRECTION")
                + f"\n  no hand transcriptions at {gold}; skipped")
    if not readings.exists():
        return section("OCR: CER/WER BEFORE vs AFTER CORRECTION") + "\n  no readings"
    out = [section("OCR: CER/WER BEFORE vs AFTER CORRECTION")]
    for text_only in (True, False):
        what = ("text regions only (isolates the reader)" if text_only
                else "every region (what reaches the notes)")
        try:
            score = evaluate_ocr(gold, readings, text_only=text_only)
        except ValueError as exc:
            out.append(f"  {what}: {exc}")
            continue
        out.append(ocr_report(score, f"correction, {what}"))
        out.append("")
    return "\n".join(out)


def sample_readings(readings: list[dict], limit: int = 4) -> str:
    lines = [section("SAMPLE READINGS")]
    for reading in readings[:limit]:
        lines.append(f"\n  board {reading['index']} @ "
                     f"{format_timestamp(reading['timestamp'])}  "
                     f"({len(reading.get('regions', []))} regions)")
        for region in reading.get("regions", [])[:4]:
            content = str(region.get("content", "")).replace("\n", " / ")
            if len(content) > 96:
                content = content[:93] + "..."
            lines.append(
                f"    r{region['order']:<3}{region['used_label']:<12}"
                f"conf {region['confidence']:.2f}  {content}"
            )
    return "\n".join(lines)


# -------------------------------------------------------------------- driver

def inspect(video_id: str, cache_root: Path, labels_dir: Path) -> str:
    cache_dir = cache_root / video_id
    routes_data = load(cache_dir, "board_route")
    if not routes_data:
        return f"\n{video_id}: no board_route cache; run Phase 3 on it first"

    routes = routes_data["routes"]
    corrected = load(cache_dir, "ocr_correct") or {}

    parts = [
        f"\n{'#' * 78}\n# {video_id}\n{'#' * 78}",
        layout_report(routes),
        region_class_table(routes),
        frame_router_report(cache_dir, labels_dir, video_id),
        region_router_report(routes, labels_dir / "board_regions_gold.json"),
        ocr_section(cache_dir, labels_dir, video_id),
    ]
    if corrected.get("readings"):
        parts.append(sample_readings(corrected["readings"]))
        parts.append(section("STAGE STATS"))
        for name in ("board_route", "ocr", "ocr_correct"):
            stats = (load(cache_dir, name) or {}).get("stats", {})
            parts.append(f"  {name:<14}{json.dumps(stats)}")
    return "\n".join(parts)


def router_versions_report(labels_dir: Path, checkpoints: list[Path]) -> str:
    """v1 vs v2 on the same held-out hand-labelled crops.

    The only comparison that supports a claim that one router is better than
    the other: same crops, same human labels, neither version having seen them.
    """
    from lecturelens.routers.train_board_router import load_gold, read_manifest

    gold = load_gold(labels_dir / "board_regions_gold.json")
    if not gold:
        return section("BOARD ROUTER v1 vs v2") + "\n  no gold crop labels; skipped"

    manifest = labels_dir / "board_regions.csv"
    if not manifest.exists():
        return section("BOARD ROUTER v1 vs v2") + "\n  no crop manifest; skipped"

    rows = {row.path: row for row in read_manifest(manifest)}
    paths = [p for p in gold if p in rows]
    if not paths:
        return section("BOARD ROUTER v1 vs v2") + "\n  gold crops are not in the manifest"

    truth = [gold[p] for p in paths]
    out = [section("BOARD ROUTER v1 vs v2")]
    out.append(f"  {len(paths)} held-out hand-labelled crop(s); "
               "'skip' crops are excluded as unanswerable under four classes\n")

    # v1 is read from the manifest: those are the teacher's own predictions,
    # made when the pipeline ran, not re-derived here.
    v1 = [rows[p].teacher_label for p in paths]
    out.append(router_report(score_router(truth, v1, labels=LABELS),
                             "v1  CLIP zero-shot"))

    for checkpoint in checkpoints:
        if not checkpoint.exists():
            continue
        try:
            from lecturelens.routers.board_router import MobileNetBoardRouter

            student = MobileNetBoardRouter(checkpoint, device="cpu")
            predicted = [student.predict(p).label for p in paths]
        except Exception as exc:                      # pragma: no cover
            out.append(f"\n  {checkpoint.name}: could not score ({exc})")
            continue
        out.append("")
        out.append(router_report(
            score_router(truth, predicted, labels=LABELS),
            f"v2  MobileNetV3 ({checkpoint.stem})",
        ))
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video_id", nargs="*", help="default: every cached lecture")
    parser.add_argument("--no-write", action="store_true",
                        help="print only, do not write evaluation/results")
    args = parser.parse_args(argv)

    config = load_config()
    cache_root = config.resolve_path("paths.cache")
    labels_dir = config.resolve_path("paths.labels")
    results_dir = config.resolve_path("paths.results")

    video_ids = args.video_id or sorted(
        path.parent.name for path in cache_root.glob("*/board_route.json")
    )
    if not video_ids:
        print("no lecture has Phase 3 output cached yet")
        return 1

    chunks = [inspect(vid, cache_root, labels_dir) for vid in video_ids]
    chunks.append(router_versions_report(labels_dir, [
        Path("models/board_router_mobilenetv3.pt"),
        Path("models/board_router_frozen.pt"),
    ]))
    text = "\n".join(chunks)
    print(text)

    if not args.no_write:
        out = results_dir / "phase3_report.txt"
        out.write_text(text, encoding="utf-8")
        print(f"\nwritten to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
