"""The logic behind the Streamlit app, kept out of the UI so it can be tested.

A Streamlit script reruns top to bottom on every interaction, which makes
anything written inside it awkward to test and easy to break by accident. So
the parts that decide things - which stages to run, which lectures are already
processed, what to show for an artefact that is missing - live here and are
ordinary functions.

The pipeline is long: minutes for a lecture it has not seen. Two things make
that bearable in a browser, and both are already true of the pipeline rather
than invented for the app:

- every stage caches to disk, so a lecture processed once reopens instantly
- stages are independent and ordered, so progress can be reported per stage
  rather than as a spinner that says nothing
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

#: What the app shows, and which cached artefact each tab reads.
TAB_ARTEFACTS = {
    "Notes": "notes",
    "Board": "ocr_correct",
    "Quiz": "quiz",
    "Concept map": "concept_map",
    "Chapters": "segment",
}


@dataclass
class StageProgress:
    """One step of a run, as the UI needs to show it."""

    name: str
    phase: int
    description: str
    index: int
    total: int

    @property
    def fraction(self) -> float:
        return self.index / max(1, self.total)


def processed_lectures(cache_root: Path) -> list[dict]:
    """Lectures already in the cache, most complete first.

    Lets someone open a finished lecture instead of waiting for a rerun, which
    is the difference between a demo that works and one that needs a coffee
    break first.
    """
    found: list[dict] = []
    for directory in sorted(Path(cache_root).glob("*/")):
        if not directory.is_dir():
            continue
        stages = {p.stem for p in directory.glob("*.json")}
        if not stages:
            continue
        title = directory.name
        metadata = directory / "metadata.json"
        if metadata.exists():
            try:
                title = json.loads(metadata.read_text(encoding="utf-8")).get(
                    "title", title) or title
            except (ValueError, OSError):
                pass
        found.append({
            "video_id": directory.name,
            "title": title,
            "stages": stages,
            "has_notes": "notes" in stages,
            "complete": {"notes", "quiz", "concept_map"} <= stages,
        })
    found.sort(key=lambda row: (not row["complete"], not row["has_notes"],
                                row["title"].lower()))
    return found


def load_artefact(cache_dir: Path, name: str) -> dict | None:
    """A cached stage result, or None when that stage has not run."""
    path = Path(cache_dir) / f"{name}.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError) as exc:
        log.warning("could not read %s: %s", path, exc)
        return None


def missing_message(tab: str, video_id: str) -> str:
    """What to say when a tab's artefact is not there.

    Naming the stage and the command is the difference between "nothing here"
    and something the reader can act on.
    """
    stage = TAB_ARTEFACTS.get(tab, "")
    return (
        f"No **{tab.lower()}** for this lecture yet. Run the `{stage}` stage:\n\n"
        f"```\npython -m lecturelens.pipeline \"{video_id}\" --stages {stage}\n```"
    )


def plan_stages(stage_list, selected: list[str] | None = None) -> list:
    """The stages a run will execute, in order."""
    built = [s for s in stage_list if s.implemented]
    if selected:
        wanted = set(selected)
        built = [s for s in built if s.name in wanted]
    return built


def run_stages(ctx, stages, on_progress=None) -> dict:
    """Run stages in order, reporting progress and surviving one failure.

    A stage that raises stops that stage, not the run. A lecture whose board
    cannot be read should still produce notes from its audio, and an app that
    shows nothing because one expert crashed is worse than one that shows most
    of the lecture and says what is missing.
    """
    results: dict = {}
    failures: dict[str, str] = {}
    total = len(stages)

    for index, stage in enumerate(stages, start=1):
        if on_progress:
            on_progress(StageProgress(
                name=stage.name, phase=stage.phase,
                description=stage.description, index=index - 1, total=total,
            ))
        try:
            results[stage.name] = stage.run(ctx)
            ctx.results[stage.name] = results[stage.name]
        except Exception as exc:                      # noqa: BLE001
            log.exception("stage %s failed", stage.name)
            failures[stage.name] = f"{type(exc).__name__}: {exc}"

    if on_progress:
        on_progress(StageProgress(
            name="done", phase=0, description="finished",
            index=total, total=total,
        ))
    return {"results": results, "failures": failures}


def chapter_rows(segment: dict, notes: dict | None, video_id: str | None) -> list[dict]:
    """Chapters for the app's table, titled from the notes when they exist."""
    from lecturelens.schema import format_timestamp

    titles = {}
    for note in (notes or {}).get("sections", []):
        if note.get("title"):
            titles[note["index"]] = note["title"]

    rows = []
    for section in (segment or {}).get("sections", []):
        start = float(section["start"])
        rows.append({
            "Time": format_timestamp(start),
            "Section": titles.get(section["index"], f"Section {section['index'] + 1}"),
            "Sentences": len(section.get("sentences", [])),
            "Link": (f"https://www.youtube.com/watch?v={video_id}&t={int(start)}s"
                     if video_id else ""),
        })
    return rows


def quiz_score(questions: list[dict], answers: dict[int, str]) -> dict:
    """Mark an attempt. Unanswered questions count as wrong, not as skipped."""
    correct = sum(
        1 for i, question in enumerate(questions)
        if answers.get(i) == question["answer"]
    )
    total = len(questions)
    return {
        "correct": correct,
        "total": total,
        "answered": sum(1 for i in range(total) if answers.get(i)),
        "percent": round(100 * correct / total, 1) if total else 0.0,
    }
