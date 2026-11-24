"""TextRank vs BART vs the LLM, with and without the board.

The brief asks for this comparison and it is the one the whole architecture
rests on. The claim the project makes is that merging what was *said* with
what was *written* produces notes rather than a shortened transcript. That
claim is only worth anything if the same summariser, denied the board, does
measurably worse.

Six configurations, each scored against the same hand-written reference
notes with the same ROUGE and BERTScore:

    TextRank    speech only  |  speech + board
    BART        speech only  |  speech + board
    LLM         speech only  |  speech + board   (the integrated prompt)

The summarisers are called directly on the cached sections rather than
through the pipeline. Running `--stages notes --summariser bart` six times
would overwrite the lecture's real notes five times over and re-roll every
stochastic step in between, so the six columns could differ for reasons that
have nothing to do with the summariser.

Results are cached per configuration, so an interrupted run resumes.

    .venv/Scripts/python.exe scripts/compare_summarisers.py NeNACi3Ezas

Read the controls in phase8_summary.txt before reading these numbers:
unrescaled BERTScore does not start at zero, and two unrelated pieces of
fluent English already score in the high seventies.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lecturelens.config import load_config, load_env            # noqa: E402
from lecturelens.evaluation.eval_summary import (                # noqa: E402
    load_reference,
    pair_up,
    score_bertscore,
    score_rouge,
)

log = logging.getLogger("compare")

CACHE = ROOT / "data" / "cache"
LABELS = ROOT / "data" / "labels"
RESULTS = ROOT / "evaluation" / "results"

#: (name, uses the board)
CONFIGURATIONS = [
    ("textrank", False), ("textrank", True),
    ("bart", False), ("bart", True),
    ("llm", False), ("llm", True),
]


def spoken_text(section: dict) -> str:
    return " ".join(section.get("explained") or []).strip()


def board_text(section: dict) -> str:
    """The board content for a section, as the notes expert assembles it."""
    pieces = []
    for item in section.get("board_text") or []:
        content = str(item.get("content") or "").strip()
        if content:
            pieces.append(content)
    return "\n".join(pieces)


def summarise(name: str, with_board: bool, section: dict, config,
              device: str) -> str:
    from lecturelens.experts.notes import (
        summarise_bart,
        summarise_integrated,
        summarise_textrank,
    )

    spoken = spoken_text(section)
    board = board_text(section) if with_board else ""
    if not spoken and not board:
        return ""

    if name == "textrank":
        # Extractive: it can only select sentences, so the board is offered
        # by appending it to the text it selects from.
        return summarise_textrank(f"{spoken}\n{board}".strip())
    if name == "bart":
        return summarise_bart(f"{spoken}\n{board}".strip(), device=device)
    if name == "llm":
        return summarise_integrated(
            spoken, board, config,
            equations=[str(e.get("content") or "")
                       for e in (section.get("equations") or []) if with_board],
            hints=section.get("exam_hints") if with_board else None,
        )
    raise ValueError(name)


def generate(video_id: str, name: str, with_board: bool, sections: list[dict],
             config, device: str) -> dict:
    """Summaries for one configuration, cached so a run can be resumed."""
    tag = f"{name}_{'board' if with_board else 'speech'}"
    path = CACHE / video_id / f"summaries_{tag}.json"
    done = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    started = time.time()
    for section in sections:
        key = str(section["index"])
        if key in done:
            continue
        done[key] = summarise(name, with_board, section, config, device)
        path.write_text(json.dumps(done, indent=1), encoding="utf-8")
    log.info("  %-16s %3d section(s) in %4.0fs", tag, len(done),
             time.time() - started)
    return done


def score(reference: dict, sections: list[dict], summaries: dict,
          device: str, skip_bertscore: bool) -> dict | None:
    notes = {"sections": [
        {"index": s["index"], "summary": summaries.get(str(s["index"]), "")}
        for s in sections]}
    pairs = pair_up(reference, notes)
    if not pairs:
        return None
    rouge, _ = score_rouge(pairs)
    out = {"pairs": len(pairs), **rouge}
    if not skip_bertscore:
        # Returns a dict, not a (dict, rows) pair like score_rouge does.
        bert = score_bertscore(pairs, device=device)
        out["bertscore_f1"] = bert["f1"]
    return out


def report(video_id: str, rows: list[dict]) -> str:
    lines = [
        "SUMMARISER COMPARISON",
        "=====================",
        "",
        f"Scored against the hand-written reference notes for {video_id}.",
        "The question is not which summariser writes the nicest prose - it is",
        "whether the board earns its place, so read each pair of rows together.",
        "",
        f"  {'summariser':14}{'board':>7}{'pairs':>7}{'ROUGE-1':>10}"
        f"{'ROUGE-2':>10}{'ROUGE-L':>10}{'BERTScore':>11}",
    ]
    for row in rows:
        bert = f"{row.get('bertscore_f1', 0):>10.1%}" if row.get(
            "bertscore_f1") else f"{'-':>10}"
        lines.append(
            f"  {row['summariser']:14}{('yes' if row['board'] else 'no'):>7}"
            f"{row['pairs']:>7}{row.get('rouge1', 0):>10.1%}"
            f"{row.get('rouge2', 0):>10.1%}{row.get('rougeL', 0):>10.1%}"
            f"{bert:>11}")

    lines += [
        "",
        "Unrescaled BERTScore does not start at zero - see the controls in",
        "phase8_summary.txt, where two unrelated lectures already score in the",
        "high seventies. ROUGE separates these configurations far more",
        "honestly, and ROUGE-1 is the number to read.",
        "",
        "One lecture's reference notes, six configurations. That is a direction,",
        "not a result: the brief asks for 10-15 lectures and this is 1, so any",
        "gap here could be this chapter rather than this summariser.",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video_ids", nargs="*", default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--skip-bertscore", action="store_true")
    parser.add_argument("--only", default="",
                        help="comma-separated summariser names to run")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    load_env()
    config = load_config()

    targets = args.video_ids or ["NeNACi3Ezas"]
    wanted = {w.strip() for w in args.only.split(",") if w.strip()}

    RESULTS.mkdir(parents=True, exist_ok=True)
    for video_id in targets:
        reference_path = LABELS / f"reference_notes_{video_id}.json"
        if not reference_path.exists():
            log.error("%s: no reference notes", video_id)
            continue
        reference = load_reference(reference_path)
        sections = json.loads((CACHE / video_id / "notes.json").read_text(
            encoding="utf-8"))["sections"]

        log.info("=== %s: %d sections", video_id, len(sections))
        rows = []
        for name, with_board in CONFIGURATIONS:
            if wanted and name not in wanted:
                continue
            summaries = generate(video_id, name, with_board, sections,
                                 config, args.device)
            scored = score(reference, sections, summaries, args.device,
                           args.skip_bertscore)
            if scored:
                rows.append({"summariser": name, "board": with_board, **scored})

        if not rows:
            continue
        text = report(video_id, rows)
        print("\n" + text)
        (RESULTS / "summariser_comparison.txt").write_text(text, encoding="utf-8")
        (RESULTS / "summariser_comparison.json").write_text(
            json.dumps({"video_id": video_id, "rows": rows}, indent=1),
            encoding="utf-8")
        log.info("written to %s", RESULTS / "summariser_comparison.txt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
