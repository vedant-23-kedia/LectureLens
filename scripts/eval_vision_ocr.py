"""The specialist OCR stack against a general vision-language model.

The brief asks for this comparison and it is worth making properly. The
pipeline routes each region of a board to a narrow reader - TrOCR for
handwriting, a printed-text reader, pix2tex for equations - and then repairs
the result from the transcript. The baseline is one 2B vision-language model
handed the whole board and asked what it says.

Both are scored against the same hand transcriptions, with the same
normalisation and the same CER/WER, and both read the same *preprocessed*
board image. Giving the vision model a clean original frame would measure
preprocessing rather than reading.

    .venv/Scripts/python.exe scripts/eval_vision_ocr.py OgbBtDCNELA

Slow on purpose: the model runs on the CPU, about a minute a board, because
the 2B weights do not fit in this GPU's 4.3 GB. Thirteen boards is a coffee.
Results are cached in the lecture's cache directory, so a second run scores
without re-reading.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lecturelens.evaluation.eval_ocr import error_rates, normalise  # noqa: E402
from lecturelens.experts.ocr_vision_llm import VisionLLMReader  # noqa: E402

log = logging.getLogger("eval_vision_ocr")

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "cache"
LABELS = ROOT / "data" / "labels"
RESULTS = ROOT / "evaluation" / "results"

#: Tolerance when matching a transcription's timestamp to a board, matching
#: eval_ocr's own. A board index shifts whenever keyframe selection changes.
TIME_TOLERANCE = 2.0


def read_boards(video_id: str, reader: VisionLLMReader,
                wanted: set[float]) -> dict:
    """Run the vision model over the boards that have a transcription."""
    cache_dir = CACHE / video_id
    out_path = cache_dir / "ocr_vision_llm.json"
    done = {}
    if out_path.exists():
        done = {float(k): v for k, v in
                json.loads(out_path.read_text(encoding="utf-8")).items()}

    boards = json.loads((cache_dir / "board_preprocess.json").read_text(
        encoding="utf-8"))["boards"]

    for board in boards:
        stamp = float(board["timestamp"])
        if not any(abs(stamp - w) <= TIME_TOLERANCE for w in wanted):
            continue
        if stamp in done:
            continue
        started = time.time()
        done[stamp] = reader.read(board["path"])
        log.info("  board %2d @%6.0fs read in %3.0fs (%d chars)",
                 board["index"], stamp, time.time() - started, len(done[stamp]))
        out_path.write_text(json.dumps({str(k): v for k, v in done.items()},
                                       indent=1), encoding="utf-8")
    return done


def compare(video_id: str, reader: VisionLLMReader) -> dict | None:
    gold_path = LABELS / f"board_text_{video_id}.json"
    if not gold_path.exists():
        log.error("%s: no hand transcriptions", video_id)
        return None

    gold = json.loads(gold_path.read_text(encoding="utf-8"))["transcriptions"]
    wanted = {float(e["timestamp"]) for e in gold}
    vision = read_boards(video_id, reader, wanted)

    readings = json.loads((CACHE / video_id / "ocr_correct.json").read_text(
        encoding="utf-8"))["readings"]
    by_time = {round(float(r["timestamp"]), 1): r for r in readings}

    rows = []
    for entry in sorted(gold, key=lambda e: e["index"]):
        stamp = float(entry["timestamp"])
        pipeline = by_time.get(round(stamp, 1))
        match = next((v for k, v in vision.items()
                      if abs(k - stamp) <= TIME_TOLERANCE), None)
        if pipeline is None or match is None:
            continue
        truth = entry["text"]
        p_cer, p_wer = error_rates(truth, pipeline.get("text_content") or "")
        v_cer, v_wer = error_rates(truth, match)
        rows.append({
            "index": entry["index"], "timestamp": stamp,
            "pipeline_cer": round(p_cer, 4), "pipeline_wer": round(p_wer, 4),
            "vision_cer": round(v_cer, 4), "vision_wer": round(v_wer, 4),
            "winner": ("vision" if v_cer < p_cer - 1e-9
                       else "pipeline" if p_cer < v_cer - 1e-9 else "tie"),
        })
    return {"video_id": video_id, "boards": rows} if rows else None


def report(result: dict) -> str:
    rows = result["boards"]
    n = len(rows)

    def mean(key):
        return sum(r[key] for r in rows) / n

    def median(key):
        values = sorted(r[key] for r in rows)
        middle = n // 2
        return (values[middle] if n % 2
                else (values[middle - 1] + values[middle]) / 2)

    lines = [
        "VISION-LLM vs THE SPECIALIST OCR STACK",
        "======================================",
        "",
        "Both read the same preprocessed board images and are scored against the",
        "same hand transcriptions. The pipeline routes each region to a narrow",
        "reader and then repairs it from the transcript; the baseline is one 2B",
        "vision-language model given the whole board.",
        "",
        f"  {'':22}{'mean CER':>10}{'median CER':>12}{'mean WER':>10}",
        f"  {'pipeline (routed OCR)':22}{mean('pipeline_cer'):>9.1%}"
        f"{median('pipeline_cer'):>12.1%}{mean('pipeline_wer'):>10.1%}",
        f"  {'Qwen2-VL-2B':22}{mean('vision_cer'):>9.1%}"
        f"{median('vision_cer'):>12.1%}{mean('vision_wer'):>10.1%}",
        "",
        "  The median is there because one board carries the mean. CER is",
        "  unbounded above - a reading longer than the reference can exceed",
        "  100% - and the vision model narrates rather than transcribes.",
        "",
        f"  per board: vision better on "
        f"{sum(1 for r in rows if r['winner'] == 'vision')}, "
        f"pipeline better on "
        f"{sum(1 for r in rows if r['winner'] == 'pipeline')}, "
        f"tied on {sum(1 for r in rows if r['winner'] == 'tie')}  (n={n})",
        "",
        f"  {'board':>7}{'pipeline CER':>14}{'vision CER':>12}  better",
    ]
    for row in rows:
        lines.append(
            f"  {('#' + str(row['index'])):>7}{row['pipeline_cer']:>14.1%}"
            f"{row['vision_cer']:>12.1%}  {row['winner']}")
    lines += [
        "",
        "What this says, carefully. On a typical board the two are level -",
        "median CER separates them by about a point, and the vision model is",
        "the one ahead. The gap in the mean is not accuracy, it is",
        "reliability: the specialist stack has no catastrophic readings and",
        "the general model has three kinds of them. A router sending crops to",
        "narrow readers is not better at reading than a 2B vision model. It",
        "is better at never doing something else instead.",
        "",
        "Three failure modes, all the general model's and none of them the",
        "specialist stack's:",
        "",
        "  - grounding mode. Asked to 'transcribe' it answers with a bounding",
        "    box - `(494,478),(792,879)` - not the text. It did this on 2 of 13",
        "    boards even on the plainest wording, and the prompt has to be",
        "    retried. Qwen2-VL is a general model and reading is one of several",
        "    things the same words could be asking it for.",
        "  - decoding loops. One diagram-heavy board came back as",
        "    '**Focal length**' forty times, 1844 characters against a hundred",
        "    of reference, scoring 1714% CER on its own. A repetition penalty",
        "    and an n-gram block stop it.",
        "  - narration. On the lens board it read the lens-maker equation",
        "    correctly in LaTeX - better than the pipeline did - and then",
        "    explained it, adding that mu is 'the power of the lens'. It is the",
        "    refractive index. That is a fabrication on a board that did not",
        "    say it, from the model being asked to read and choosing to teach.",
        "",
        "Read with the reference in mind. The transcriptions record the text",
        "VISIBLE IN THE PREPROCESSED IMAGE, so a reader is credited for reading",
        "a clipped word as clipped. A model that silently completes it from",
        "context is penalised here and may still be more useful in the notes -",
        "which is the same reference problem that made OCR correction look",
        "worthless. See lecturelens.evaluation.eval_ocr.",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video_ids", nargs="*", default=None)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    targets = args.video_ids or ["OgbBtDCNELA"]

    reader = VisionLLMReader(device=args.device)
    log.info("loading the vision model (this takes a minute)...")
    if not reader.load():
        log.error("the vision model could not be loaded; nothing to compare")
        return 1

    RESULTS.mkdir(parents=True, exist_ok=True)
    for video_id in targets:
        log.info("=== %s", video_id)
        result = compare(video_id, reader)
        if not result:
            continue
        text = report(result)
        print("\n" + text)
        (RESULTS / "vision_ocr.txt").write_text(text, encoding="utf-8")
        (RESULTS / "vision_ocr.json").write_text(
            json.dumps(result, indent=1), encoding="utf-8")
        log.info("written to %s", RESULTS / "vision_ocr.txt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
