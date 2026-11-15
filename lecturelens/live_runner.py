"""Run a live class end to end: capture it, and refresh the notes as it goes.

    python -m lecturelens.live_runner --id monday-thermo --minutes 50

Capture lives in `lecturelens/ingestion/live.py`; this is the part that joins
it to the pipeline. Every refresh it writes the accumulated transcript and
board frames into the cache and re-runs the stages from `clean` onward, so the
notes, quiz and concept map come from the same components the offline pipeline
uses - there is no second, simpler implementation for live.

Two details matter and are easy to get wrong:

**Stale cache.** Every stage returns its cached result if one exists, which is
what makes reopening a lecture instant. On a refresh that is exactly wrong:
`clean` would hand back the transcript as it stood five minutes ago and the
notes would never grow. So each refresh clears the stages it is about to run.

**Cost.** Reading the board is the slow part, minutes per refresh on a CPU,
and a refresh that takes longer than the interval would never finish before
the next one. So the default refresh runs the text branch only and the board
is read once at the end, when there is no clock. `--board-every-update` is
there for a machine that can afford it.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

from lecturelens import pipeline
from lecturelens.cache import Cache
from lecturelens.config import load_config, load_env, resolve_device
from lecturelens.ingestion import live as live_capture
from lecturelens.schema import format_timestamp

log = logging.getLogger(__name__)

#: Written by live capture itself, so the pipeline must never recompute them.
CAPTURED = ("ingest", "transcribe", "keyframes")

#: The board branch: correct but slow, and skipped on in-class refreshes.
BOARD_STAGES = ("board_preprocess", "board_route", "ocr", "ocr_correct")


def stages_for(include_board: bool) -> list:
    """The stages a refresh should run, in pipeline order."""
    skip = set(CAPTURED)
    if not include_board:
        skip |= set(BOARD_STAGES)
    return [s for s in pipeline.STAGES if s.implemented and s.name not in skip]


def board_placeholders(ctx) -> None:
    """Stand in for the board branch so the text branch can run without it.

    Leaving the board stages out of the refresh list is not enough to skip
    them. Every stage falls back to computing its own input - `align` asks for
    `ocr_correct`, which asks for `ocr`, and so on back to the video - so
    omitting them from the list only means they get run from further down the
    chain, which is how the first live run crashed looking for a video file
    that live capture never produces.

    So the chain is satisfied with empty results instead. `live_pending` marks
    them, because "the board has not been read yet" and "the board was read and
    was blank" are different facts and the second one would be a lie. The notes
    produced during class are therefore from the audio alone; the pass at the
    end clears these and reads the board properly.

    The reason this is a placeholder rather than incremental OCR: `stage_ocr`
    caches all-or-nothing, so re-running it after each refresh would re-read
    every board from the start of the class, and by mid-lecture a refresh would
    outlast its own interval. Reading only the new boards means making that
    stage resumable, which is a change to Phase 3 rather than to Phase 7.
    """
    pending = {"live_pending": True, "boards": 0, "regions": 0}
    for name, payload in (
        ("board_preprocess", {"boards": [], "stats": dict(pending)}),
        ("board_route", {"routes": [], "stats": dict(pending)}),
        ("ocr", {"readings": [], "stats": dict(pending)}),
        ("ocr_correct", {"readings": [], "stats": dict(pending), "keywords": []}),
    ):
        ctx.cache.save(name, payload)
        ctx.results[name] = payload


def refresh(ctx, stages, with_placeholders: bool = False) -> dict:
    """Re-run the given stages over everything captured so far.

    The cache is cleared for each stage first: a cached `clean` from the last
    refresh describes a shorter class, and keeping it would freeze the notes at
    whatever they said five minutes ago.
    """
    for stage in stages:
        ctx.cache.clear(stage.name)
    ctx.results = {}
    if with_placeholders:
        board_placeholders(ctx)

    from lecturelens.app_support import run_stages

    return run_stages(ctx, stages)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--id", required=True,
                        help="name for this class; becomes its cache directory")
    parser.add_argument("--minutes", type=float, default=None,
                        help="stop after this long (default: until Ctrl-C)")
    parser.add_argument("--title", default=None, help="title for the notes")
    parser.add_argument("--config", default=None)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--no-screen", action="store_true",
                        help="audio only; skip screen capture and the board branch")
    parser.add_argument("--board-every-update", action="store_true",
                        help="read the board on every refresh, not just at the end")
    parser.add_argument("--audio-device", default=None,
                        help="loopback device name (default: the default speaker)")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    load_env()
    config = load_config(args.config)
    device = resolve_device(args.device)

    cache = Cache(root=config.resolve_path("paths.cache"), video_id=args.id,
                  enabled=True)
    cache_dir = Path(config.resolve_path("paths.cache")) / args.id
    cache_dir.mkdir(parents=True, exist_ok=True)

    ctx = pipeline.PipelineContext(
        source=f"live:{args.id}", config=config, cache=cache, device=device,
        results={}, output_dir=None,
    )

    try:
        session = live_capture.session_from_config(
            config, cache_dir, device=device,
            title=args.title or args.id,
            with_screen=not args.no_screen,
            audio=(live_capture.LoopbackAudio(device=args.audio_device)
                   if args.audio_device else None),
        )
    except Exception as exc:                           # noqa: BLE001
        # Capture needs real hardware: a loopback-capable output device and a
        # screen. Saying which one is missing beats a traceback from inside a
        # sound library.
        print(f"Could not open the capture devices: {type(exc).__name__}: {exc}",
              file=sys.stderr)
        print("\nLive mode needs system-audio loopback and a visible screen. "
              "On a headless machine, or over a remote session with no audio "
              "device, record the class and run the normal pipeline on the "
              "file instead.", file=sys.stderr)
        return 2

    in_class = stages_for(include_board=args.board_every_update)
    at_end = stages_for(include_board=not args.no_screen)
    print(f"Capturing {args.id}. Notes refresh every "
          f"{session.update_every_seconds / 60:.0f} min. Ctrl-C to stop.\n")

    def on_update(sess) -> None:
        sess.write_artefacts(args.id)
        started = time.monotonic()
        outcome = refresh(ctx, in_class,
                          with_placeholders=not args.board_every_update)
        notes = outcome["results"].get("notes") or {}
        print(f"  [{format_timestamp(sess.elapsed)}] "
              f"{len(sess.segments)} segments, {len(sess.keyframes)} boards, "
              f"{len(notes.get('sections', []))} sections "
              f"({time.monotonic() - started:.0f}s)")
        for stage, why in outcome["failures"].items():
            print(f"    {stage} failed: {why}")

    stats = session.run(
        duration=args.minutes * 60 if args.minutes else None,
        on_update=on_update,
    )

    print("\nClass over. Reading the board and writing the final notes.")
    session.write_artefacts(args.id)
    outcome = refresh(ctx, at_end)
    for stage, why in outcome["failures"].items():
        print(f"  {stage} failed: {why}")

    print(f"\nCaptured {format_timestamp(stats['elapsed'])} in "
          f"{stats['chunks']} chunks: {stats['segments']} transcript segments, "
          f"{stats['keyframes']} board states"
          + (f", {stats['failed_chunks']} chunks lost"
             if stats["failed_chunks"] else "") + ".")
    print(f"Everything is in {cache_dir}")
    print("Open it in the app with: streamlit run app/streamlit_app.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
