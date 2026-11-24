"""Reproduce every number and table in the report, in one command.

    python scripts/reproduce_all.py
    python scripts/reproduce_all.py --quick      # skip what needs a GPU hour
    python scripts/reproduce_all.py --only phase3,phase8

Phase 8 asks that one script reproduce every number and chart. This is that
script. It does not recompute the *pipeline* - transcribing and reading boards
again would take hours and is not what "reproduce the numbers" means - it
re-derives every measurement from the cached stage outputs and the
hand-labelled data, and writes the tables to evaluation/results/.

Each step says plainly whether it ran, and why not if it did not. A step that
needs human data nobody has written yet is reported as missing rather than
skipped quietly, because a report with a silently absent section is worse than
one that says "not measured".
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "evaluation" / "results"
PY = sys.executable


@dataclass
class Step:
    """One measurement, and what it needs before it can be made."""

    key: str
    title: str
    command: list[str]
    needs: list[Path] = field(default_factory=list)
    slow: bool = False
    note: str = ""

    def missing(self) -> list[Path]:
        return [p for p in self.needs if not p.exists()]


def steps(lectures: list[str]) -> list[Step]:
    labels = ROOT / "data" / "labels"
    return [
        Step(
            "phase3", "Phase 3 - board router and OCR (CER/WER)",
            [PY, "scripts/inspect_phase3.py", *lectures],
            needs=[labels / "board_regions_gold.json",
                   labels / "board_text_OgbBtDCNELA.json"],
            note="CER needs hand-transcribed board frames",
        ),
        Step(
            "phase4", "Phase 4 - discourse router",
            [PY, "scripts/inspect_phase4.py", *lectures],
            needs=[labels / "transcript_sentences.csv"],
        ),
        Step(
            "phase5", "Phase 5 - fusion and cross-modal references",
            [PY, "scripts/inspect_phase5.py", *lectures],
        ),
        Step(
            "board_cv", "Board router - cross-validated vs CLIP",
            [PY, "-m", "lecturelens.routers.cv_board_router",
             "--device", "cuda", "--folds", "5", "--epochs", "15",
             "--unfreeze"],
            needs=[labels / "board_regions_gold.json",
                   labels / "board_regions.csv"],
            slow=True,
        ),
        Step(
            "transcript_cv", "Discourse router - cross-validated, 3 systems",
            [PY, "-m", "lecturelens.routers.cv_transcript_router",
             "--device", "cuda", "--folds", "5"],
            needs=[labels / "transcript_sentences.csv"],
            slow=True,
        ),
        Step(
            "notes_quality", "Notes quality - against a human review",
            [PY, "scripts/eval_notes_quality.py"],
            note="counts the faults a review of the Ray Optics notes found",
        ),
        Step(
            "phase8_summary", "Phase 8 - summary quality (ROUGE, BERTScore)",
            [PY, "scripts/eval_summaries.py"],
            needs=list(labels.glob("reference_notes_*.json"))[:1]
            or [labels / "reference_notes_<lecture>.json"],
            note="needs reference notes a person wrote",
        ),
        Step(
            "summariser_cv", "Summarisers compared - TextRank, BART, LLM, "
                             "with and without the board",
            [PY, "scripts/compare_summarisers.py", "--device", "cuda"],
            needs=list(labels.glob("reference_notes_*.json"))[:1]
            or [labels / "reference_notes_<lecture>.json"],
            slow=True,
            note="six configurations; one lecture's references so far",
        ),
        Step(
            "vision_ocr", "OCR - the routed stack against a vision-LLM",
            [PY, "scripts/eval_vision_ocr.py", "OgbBtDCNELA"],
            needs=[labels / "board_text_OgbBtDCNELA.json"],
            slow=True,
            note="downloads a 2B model and reads on the CPU, ~20 minutes",
        ),
        Step(
            "pdf_math", "The exported PDFs actually draw their equations",
            [PY, "scripts/check_pdf_math.py", "--all"],
            note="counts path objects in the PDF, not elements in the HTML",
        ),
    ]


def run(step: Step, dry: bool) -> tuple[str, float, str]:
    missing = step.missing()
    if missing:
        return "missing", 0.0, f"needs {', '.join(p.name for p in missing)}"
    if dry:
        return "would run", 0.0, " ".join(step.command[-3:])

    started = time.monotonic()
    result = subprocess.run(step.command, cwd=ROOT, capture_output=True,
                            text=True, encoding="utf-8", errors="replace")
    elapsed = time.monotonic() - started
    if result.returncode != 0:
        tail = (result.stderr or result.stdout or "").strip().splitlines()
        return "FAILED", elapsed, tail[-1] if tail else "no output"
    return "ok", elapsed, ""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lectures", default="",
                        help="comma-separated video ids (default: all cached)")
    parser.add_argument("--only", default="",
                        help="comma-separated step keys")
    parser.add_argument("--quick", action="store_true",
                        help="skip the steps that retrain a model")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    lectures = [x for x in args.lectures.split(",") if x]
    chosen = {x for x in args.only.split(",") if x}

    RESULTS.mkdir(parents=True, exist_ok=True)
    plan = steps(lectures)
    if chosen:
        plan = [s for s in plan if s.key in chosen]
    if args.quick:
        plan = [s for s in plan if not s.slow]

    print(f"Reproducing {len(plan)} measurement(s); tables go to {RESULTS}\n")
    outcomes = []
    for step in plan:
        print(f"  {step.title}")
        status, elapsed, detail = run(step, args.dry_run)
        mark = {"ok": "ok ", "missing": "-- ", "FAILED": "!! ",
                "would run": ".. "}[status]
        timing = f" ({elapsed:.0f}s)" if elapsed >= 1 else ""
        print(f"    {mark}{status}{timing}"
              + (f" - {detail}" if detail else ""))
        if status == "missing" and step.note:
            print(f"       {step.note}")
        outcomes.append((step, status))
        print()

    ran = sum(1 for _, s in outcomes if s == "ok")
    missing = [s for s, st in outcomes if st == "missing"]
    failed = [s for s, st in outcomes if st == "FAILED"]

    print("-" * 68)
    print(f"{ran} measurement(s) reproduced")
    if missing:
        print(f"{len(missing)} not measured, for want of data a person has to "
              f"produce:")
        for step in missing:
            print(f"  - {step.title}: {step.note or 'missing inputs'}")
    if failed:
        print(f"{len(failed)} FAILED:")
        for step in failed:
            print(f"  - {step.title}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
