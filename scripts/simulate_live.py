"""Replay a recorded lecture as if it were a live class.

Live mode reads a sound device and a screen. Neither exists in a test suite,
and holding a real class every time the code changes is not a way to keep it
working - so this replaces only those two drivers. Audio comes from a WAV
instead of a loopback, screenshots come from frames of the MP4 instead of a
monitor, and everything else is the production path: the same chunking, the
same real speech expert, the same change detection, the same artefacts, and
the same downstream stages re-run on an interval.

What it therefore proves, and what it does not. It proves the whole of live
mode except `LoopbackAudio.record` and `MonitorScreen.grab` - that chunks are
transcribed and placed at the right lecture time, that board states are found
without being able to see the future, and that the files written drive the
offline stages unchanged. It cannot prove that `soundcard` returns this
machine's output rather than silence; only a real class shows that.

    python scripts/simulate_live.py --video data/raw/OgbBtDCNELA.mp4 \
        --audio data/raw/OgbBtDCNELA.wav --minutes 4
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lecturelens import live_runner                                # noqa: E402
from lecturelens.cache import Cache                                # noqa: E402
from lecturelens.config import load_config, load_env, resolve_device  # noqa: E402
from lecturelens.ingestion import live as live_capture             # noqa: E402
from lecturelens.media import decode_audio                         # noqa: E402
from lecturelens import pipeline                                   # noqa: E402
from lecturelens.schema import format_timestamp                    # noqa: E402

log = logging.getLogger("simulate_live")


class FileAudio:
    """Hands out a recorded WAV the way a loopback hands out the speaker.

    No sleeping: the point is to replay an hour of class in the time it takes
    to transcribe it, not to sit through it again.
    """

    def __init__(self, path: Path, sample_rate: int = 16000):
        self.sample_rate = sample_rate
        self.samples = decode_audio(path)
        self.position = 0
        log.info("audio: %s, %.1f minutes",
                 Path(path).name, len(self.samples) / sample_rate / 60)

    def record(self, seconds: float) -> "np.ndarray":
        want = int(seconds * self.sample_rate)
        block = self.samples[self.position:self.position + want]
        self.position += want
        if len(block) < want:            # past the end: silence, like a muted call
            block = np.pad(block, (0, want - len(block)))
        return block.astype(np.float32)

    def close(self) -> None:
        pass


class VideoScreen:
    """Frames of a video, the way a monitor hands out screenshots.

    Seeks by timestamp rather than reading sequentially, because the live loop
    samples every few seconds and decoding everything in between would be
    wasted work.
    """

    def __init__(self, path: Path):
        import cv2

        self.capture = cv2.VideoCapture(str(path))
        if not self.capture.isOpened():
            raise RuntimeError(f"could not open {path}")
        self.fps = self.capture.get(cv2.CAP_PROP_FPS) or 25.0
        self.clock = 0.0
        self.interval = 0.0
        self.last = None
        log.info("screen: %s at %.1f fps", Path(path).name, self.fps)

    def grab(self):
        import cv2

        self.capture.set(cv2.CAP_PROP_POS_MSEC, self.clock * 1000.0)
        ok, frame = self.capture.read()
        self.clock += self.interval
        if not ok:
            # Past the end of the video: hold the last frame, as a screen
            # would when nothing is moving.
            return self.last if self.last is not None else np.zeros(
                (720, 1280, 3), dtype=np.uint8)
        self.last = frame
        return frame

    def close(self) -> None:
        self.capture.release()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", required=True)
    parser.add_argument("--audio", default=None,
                        help="WAV to replay (default: extracted from the video)")
    parser.add_argument("--id", default="live_simulation")
    parser.add_argument("--minutes", type=float, default=4.0)
    parser.add_argument("--chunk", type=float, default=60.0)
    parser.add_argument("--refresh", type=float, default=120.0,
                        help="seconds of class between note refreshes")
    parser.add_argument("--board", action="store_true",
                        help="also read the board at the end (slow on a CPU)")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    for noisy in ("faster_whisper", "lecturelens.experts.speech"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    load_env()
    config = load_config()
    device = resolve_device(args.device)

    audio_path = Path(args.audio) if args.audio else None
    if audio_path is None:
        from lecturelens.ingestion.upload import extract_audio
        audio_path = extract_audio(args.video, config.resolve_path("paths.raw"))

    cache_root = config.resolve_path("paths.cache")
    cache_dir = Path(cache_root) / args.id
    cache_dir.mkdir(parents=True, exist_ok=True)

    screen = VideoScreen(Path(args.video))
    session = live_capture.LiveSession(
        cache_dir=cache_dir,
        audio=FileAudio(audio_path),
        screen=screen,
        transcriber=live_capture.speech_transcriber(config, device=device),
        chunk_seconds=args.chunk,
        screen_interval=float(config.get("live.screen_capture_interval", 5.0)),
        update_every_seconds=args.refresh,
        sigma=float(config.get("keyframes.adaptive_sigma", 2.0)),
        min_gap_seconds=float(config.get("keyframes.min_gap_seconds", 10)),
        max_gap_seconds=float(config.get("keyframes.max_gap_seconds", 60)),
        title=f"Simulated live class ({Path(args.video).stem})",
    )
    screen.interval = session.screen_interval

    ctx = pipeline.PipelineContext(
        source=f"live:{args.id}", config=config,
        cache=Cache(root=cache_root, video_id=args.id, enabled=True),
        device=device, results={}, output_dir=None,
    )
    in_class = live_runner.stages_for(include_board=False)
    print(f"\nReplaying {args.minutes:.0f} minutes of class in "
          f"{args.chunk:.0f}s chunks, refreshing every {args.refresh:.0f}s "
          f"of class time.\n")

    def on_update(sess) -> None:
        sess.write_artefacts(args.id)
        started = time.monotonic()
        outcome = live_runner.refresh(ctx, in_class, with_placeholders=True)
        notes = outcome["results"].get("notes") or {}
        print(f"  [{format_timestamp(sess.elapsed)}] "
              f"{len(sess.segments):3d} segments  "
              f"{len(sess.keyframes):2d} boards  "
              f"{len(notes.get('sections', [])):2d} sections  "
              f"({time.monotonic() - started:.0f}s)")
        for stage, why in outcome["failures"].items():
            print(f"      {stage} failed: {why}")

    stats = session.run(duration=args.minutes * 60, on_update=on_update)

    session.write_artefacts(args.id)
    if args.board:
        print("\nReading the board, then writing the final notes.")
        outcome = live_runner.refresh(
            ctx, live_runner.stages_for(include_board=True))
        for stage, why in outcome["failures"].items():
            print(f"  {stage} failed: {why}")

    print(f"\n{stats}")
    notes = ctx.results.get("notes") or {}
    for section in notes.get("sections", [])[:4]:
        print(f"\n--- {format_timestamp(section['start'])} "
              f"{section.get('title') or 'untitled'} ---")
        print((section.get("summary") or "")[:400])
    print(f"\nCache: {cache_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
