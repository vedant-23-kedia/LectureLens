"""LectureLens end-to-end pipeline.

Phase 0 wires up the CLI, config, and cache, and declares every stage the
pipeline will eventually run. Stages are filled in phase by phase; an unbuilt
stage reports itself as pending rather than failing, so the command is runnable
from day one and shows exactly how far the build has got.

    python -m lecturelens.pipeline --help
    python -m lecturelens.pipeline --status
    python -m lecturelens.pipeline "https://www.youtube.com/watch?v=..."
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass
from typing import Callable

from lecturelens.cache import Cache, video_id_for
from lecturelens.config import Config, load_config, load_env, resolve_device
from lecturelens.stages import audio as audio_stages
from lecturelens.stages import discourse as discourse_stages
from lecturelens.stages import export as export_stages
from lecturelens.stages import notes as notes_stages
from lecturelens.stages import concept_map as concept_map_stages
from lecturelens.stages import quiz as quiz_stages
from lecturelens.stages import fusion as fusion_stages
from lecturelens.stages import ocr as ocr_stages
from lecturelens.stages import vision as vision_stages

log = logging.getLogger("lecturelens")


@dataclass
class Stage:
    """One step of the pipeline, and the phase that builds it."""

    name: str
    phase: int
    description: str
    run: Callable[["PipelineContext"], object] | None = None

    @property
    def implemented(self) -> bool:
        return self.run is not None


@dataclass
class PipelineContext:
    """Everything a stage needs: the source, the config, and the cache."""

    source: str
    config: Config
    cache: Cache
    device: str
    results: dict
    #: Where Phase 6 writes notes.md / notes.pdf. None means the video's
    #: cache directory, which keeps a run self-contained.
    output_dir: str | None = None


# The full stage list. `run=None` means "not built yet"; each phase fills in its
# own stages and nothing else changes.
STAGES: list[Stage] = [
    Stage("ingest", 1, "Fetch YouTube transcript/audio or read an uploaded file",
          run=audio_stages.stage_ingest),
    Stage("transcribe", 1, "faster-whisper speech-to-text with timestamps",
          run=audio_stages.stage_transcribe),
    Stage("clean", 1, "Restore punctuation, drop fillers, split sentences",
          run=audio_stages.stage_clean),
    Stage("segment", 1, "Embedding-based topic segmentation into timed sections",
          run=audio_stages.stage_segment),
    Stage("keyframes", 2, "Sample frames and keep board states via SSIM change detection",
          run=vision_stages.stage_keyframes),
    Stage("board_preprocess", 2, "Crop board, remove lecturer, CLAHE, auto-invert",
          run=vision_stages.stage_board_preprocess),
    Stage("board_route", 3, "Route each board image to printed/handwriting/equation/diagram",
          run=ocr_stages.stage_board_route),
    Stage("ocr", 3, "Run the routed OCR expert on each board image",
          run=ocr_stages.stage_ocr),
    Stage("ocr_correct", 3, "Fix OCR with transcript-guided vocabulary and fuzzy matching",
          run=ocr_stages.stage_ocr_correct),
    Stage("transcript_route", 4, "Tag each sentence with its discourse class",
          run=discourse_stages.stage_transcript_route),
    Stage("align", 5, "Attach board items to transcript sections by timestamp",
          run=fusion_stages.stage_align),
    Stage("fuse", 5, "Resolve cross-modal references and merge by confidence",
          run=fusion_stages.stage_fuse),
    Stage("notes", 6, "Summarise each section from transcript plus board content",
          run=notes_stages.stage_notes),
    Stage("quiz", 6, "Generate MCQs across Bloom's levels with embedding distractors",
          run=quiz_stages.stage_quiz),
    Stage("concept_map", 6, "Extract concepts and relations into a graph",
          run=concept_map_stages.stage_concept_map),
    Stage("export", 6, "Write notes.md, notes.pdf, quiz.json, concept_map.html",
          run=export_stages.stage_export),
]

STAGES_BY_NAME = {stage.name: stage for stage in STAGES}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m lecturelens.pipeline",
        description=(
            "LectureLens: turn a lecture video into sectioned notes, a quiz and "
            "a concept map, using both the spoken audio and the board content."
        ),
        epilog="Run with --status to see which stages are built.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "source",
        nargs="?",
        help="YouTube URL, or path to a video/audio/transcript file",
    )
    parser.add_argument(
        "-c",
        "--config",
        default=None,
        metavar="PATH",
        help="config file to use (default: config.yaml at the project root)",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        metavar="DIR",
        help="where to write notes/quiz/concept map (default: the video's cache dir)",
    )
    parser.add_argument(
        "--stages",
        default=None,
        metavar="A,B,C",
        help="run only these stages, comma-separated (default: all)",
    )
    parser.add_argument(
        "--from-stage",
        default=None,
        metavar="NAME",
        help="skip ahead and start at this stage, reusing cached earlier results",
    )
    parser.add_argument(
        "--device",
        default=None,
        choices=["auto", "cpu", "cuda"],
        help="override runtime.device from the config",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="recompute everything instead of reading data/cache/<video_id>",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="list every stage with the phase that builds it, then exit",
    )
    parser.add_argument(
        "--list-stages",
        action="store_true",
        help="print stage names only (for scripting), then exit",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="debug-level logging",
    )
    return parser


def print_status() -> None:
    built = sum(stage.implemented for stage in STAGES)
    print(f"LectureLens stages ({built}/{len(STAGES)} built)\n")
    current_phase = None
    for stage in STAGES:
        if stage.phase != current_phase:
            current_phase = stage.phase
            print(f"  Phase {current_phase}")
        mark = "x" if stage.implemented else " "
        print(f"    [{mark}] {stage.name:<18} {stage.description}")
    print()


def select_stages(args: argparse.Namespace) -> list[Stage]:
    stages = STAGES
    if args.from_stage:
        if args.from_stage not in STAGES_BY_NAME:
            raise SystemExit(f"unknown stage: {args.from_stage}")
        start = next(i for i, s in enumerate(stages) if s.name == args.from_stage)
        stages = stages[start:]
    if args.stages:
        wanted = [name.strip() for name in args.stages.split(",") if name.strip()]
        unknown = [name for name in wanted if name not in STAGES_BY_NAME]
        if unknown:
            raise SystemExit(f"unknown stage(s): {', '.join(unknown)}")
        stages = [s for s in stages if s.name in wanted]
    return stages


def run(args: argparse.Namespace) -> int:
    load_env()
    config = load_config(args.config)
    device = resolve_device(args.device or config.get("runtime.device", "auto"))

    cache_enabled = config.get("runtime.cache_enabled", True) and not args.no_cache
    cache = Cache(
        root=config.resolve_path("paths.cache"),
        video_id=video_id_for(args.source),
        enabled=cache_enabled,
    )

    log.info("source=%s video_id=%s device=%s", args.source, cache.video_id, device)
    if not cache_enabled:
        log.info("cache disabled; every stage will recompute")

    ctx = PipelineContext(
        source=args.source,
        config=config,
        cache=cache,
        device=device,
        results={},
        output_dir=args.output,
    )

    pending: list[str] = []
    ran: list[str] = []
    for stage in select_stages(args):
        if not stage.implemented:
            pending.append(stage.name)
            log.debug("stage %s not built yet (phase %d)", stage.name, stage.phase)
            continue
        log.info("running stage %s", stage.name)
        ctx.results[stage.name] = stage.run(ctx)  # type: ignore[misc]
        ran.append(stage.name)

    if "segment" in ctx.results:
        summarize_sections(ctx)

    if ran:
        print(f"\nRan {len(ran)} stage(s): {', '.join(ran)}")
        print(f"Results cached under {cache.dir}")
    if pending:
        next_phase = min(STAGES_BY_NAME[name].phase for name in pending)
        print(
            f"{len(pending)} stage(s) not built yet; next up is phase {next_phase}. "
            "Run --status to see the plan."
        )
    return 0


def summarize_sections(ctx: PipelineContext) -> None:
    """Print the sections a run produced, so a phase's output is inspectable."""
    from lecturelens.schema import Section, format_timestamp

    data = ctx.results["segment"]
    sections = [Section.from_dict(s) for s in data["sections"]]
    stats = data.get("stats", {})

    print(f"\n{len(sections)} section(s)  |  mean coherence "
          f"{stats.get('mean_coherence', 0):.3f}")

    # When the video came with creator-authored chapters, score against them:
    # it is free human ground truth and turns "looks about right" into a number.
    ingest = ctx.results.get("ingest") or {}
    reference = ingest.get("reference_chapters")
    if reference and sections:
        from lecturelens.evaluation.eval_segmentation import score_sections

        score = score_sections(sections, reference)
        print(f"vs {len(reference)} creator chapters:  {score.summary()}")

    print("-" * 72)
    for section in sections:
        span = f"{format_timestamp(section.start)}-{format_timestamp(section.end)}"
        preview = section.sentences[0].text if section.sentences else ""
        if len(preview) > 68:
            preview = preview[:65] + "..."
        print(f"[{span:>15}] {len(section.sentences):>3} sent, "
              f"{section.duration:>5.0f}s")
        print(f"                  {preview}")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    if args.list_stages:
        print("\n".join(stage.name for stage in STAGES))
        return 0
    if args.status:
        print_status()
        return 0
    if not args.source:
        parser.print_help()
        return 1

    return run(args)


if __name__ == "__main__":
    sys.exit(main())
