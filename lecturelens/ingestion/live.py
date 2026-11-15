"""Capturing an online class while it happens.

A recorded lecture can be processed at leisure: download it, transcribe it,
find the board states, then run everything over the whole thing. A live class
cannot wait - by the time it ends, notes that help you follow along are too
late. So this module makes the same pipeline incremental.

What it captures, and from where:

- **audio** from a loopback of the system's own output, so it hears what the
  meeting app is playing rather than the room through a microphone
- **the screen**, every few seconds, which for an online class is the board:
  slides, a shared whiteboard, a document camera

What it does with it, every ``chunk_seconds``:

1. one chunk of audio is written as a WAV and transcribed on its own, with the
   segment times shifted by where the chunk started, so the transcript grows
2. the screenshots taken during the chunk are compared by SSIM and, exactly as
   in Phase 2, the frame **just before** a big change is kept - that is the one
   with the most board content on it

Then every ``update_every_seconds`` it writes the accumulated transcript and
keyframes into the cache in the same shape the offline stages produce, and the
caller re-runs the stages from ``clean`` onward. Nothing downstream knows it is
live: the notes, quiz and concept map come out of the same components, and the
Streamlit app opens the result like any other lecture, because it is just
another cache directory.

Where live genuinely differs from offline, and why
--------------------------------------------------
Phase 2 decides what counts as a board change by looking at the whole video's
distribution of SSIM drops and taking the outliers, because the absolute size
of a drop does not transport between videos - on a real lecture a board wipe
scored 0.07 where a fixed cutoff demanded 0.15 and so caught nothing. A live
class has no whole video to average over: at minute three there is no minute
forty. So the same outlier rule runs over a *trailing window* of recent scores
instead, which needs a warm-up before it means anything, and during that
warm-up the periodic max-gap rule is what keeps the board observed.

Peak-finding is also gone. Offline, one wipe spans two samples and the local
maximum picks the better of them; live cannot see the next sample yet, so the
minimum-gap rule does that job instead - slightly blunter, one comparison late.

Two things are deliberately injected rather than imported where they are used:
the two sources, and the clock. Live capture otherwise could only be tested by
holding a real class, and a component that can only be tested by hand does not
stay correct.

    python -m lecturelens.live_runner --id monday-thermo --minutes 50
"""

from __future__ import annotations

import json
import logging
import time
import wave
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

import numpy as np

from lecturelens.schema import TimedWord, TranscriptSegment, dump, format_timestamp
from lecturelens.vision.keyframes import (
    Keyframe,
    _prepare_for_ssim,
    adaptive_threshold,
    change_score,
)

log = logging.getLogger(__name__)

SAMPLE_RATE = 16000

#: Scores needed before the trailing-window threshold is trusted. At the
#: default five-second sampling this is a minute of class; below it the mean
#: and standard deviation are too noisy to call anything an outlier.
WARMUP_SAMPLES = 12

#: How many recent scores the threshold is computed over. Ten minutes at the
#: default interval: long enough to be a distribution, short enough that a
#: change of camera or of shared window is adapted to rather than averaged
#: away for the rest of the class.
WINDOW_SAMPLES = 120


# --------------------------------------------------------------- the sources

class AudioSource(Protocol):
    """Somewhere to read raw mono audio from."""

    sample_rate: int

    def record(self, seconds: float) -> "np.ndarray":
        """Block for `seconds` and return mono float32 samples in -1..1."""

    def close(self) -> None: ...


class ScreenSource(Protocol):
    """Somewhere to read screenshots from."""

    def grab(self) -> "np.ndarray":
        """One frame as BGR uint8, the layout OpenCV expects."""

    def close(self) -> None: ...


class LoopbackAudio:
    """System audio, captured through a loopback of the default speaker.

    A microphone would pick up the room: the lecturer's voice arriving back
    through laptop speakers, plus whoever is sitting nearby. A loopback taps
    the output stream itself, so what gets transcribed is what the meeting app
    is playing.

    The recorder is opened once and kept open across chunks. Opening it per
    chunk is tidier code and wrong: each open costs tens of milliseconds of
    silence, and a seam every minute would clip a word and leave a stutter in
    the transcript at every boundary.
    """

    def __init__(self, sample_rate: int = SAMPLE_RATE, device: str | None = None):
        import soundcard

        self.sample_rate = sample_rate
        name = device or str(soundcard.default_speaker().name)
        self._microphone = soundcard.get_microphone(name, include_loopback=True)
        self._recorder: Any = None
        log.info("live audio: loopback of %r at %d Hz", name, sample_rate)

    def _open(self):
        if self._recorder is None:
            self._recorder = self._microphone.recorder(
                samplerate=self.sample_rate, channels=1
            )
            self._recorder.__enter__()
        return self._recorder

    def record(self, seconds: float) -> "np.ndarray":
        recorder = self._open()
        frames = max(1, int(seconds * self.sample_rate))
        return np.asarray(recorder.record(numframes=frames),
                          dtype=np.float32).reshape(-1)

    def close(self) -> None:
        if self._recorder is not None:
            self._recorder.__exit__(None, None, None)
            self._recorder = None


class MonitorScreen:
    """Screenshots of one monitor.

    Monitor 0 is every screen stitched into one image, which is almost never
    wanted; 1 is the primary. An index past the end falls back rather than
    raising, so a config written on a two-screen desk still runs on a laptop.
    """

    def __init__(self, monitor: int = 1):
        import mss

        self._mss = mss.mss()
        monitors = self._mss.monitors
        if monitor >= len(monitors):
            log.warning("monitor %d does not exist; using the primary one", monitor)
            monitor = 1 if len(monitors) > 1 else 0
        self._region = monitors[monitor]
        log.info("live screen: monitor %d, %dx%d", monitor,
                 self._region["width"], self._region["height"])

    def grab(self) -> "np.ndarray":
        shot = np.asarray(self._mss.grab(self._region))
        return np.ascontiguousarray(shot[:, :, :3])    # BGRA -> BGR

    def close(self) -> None:
        self._mss.close()


# ----------------------------------------------------------------- the audio

def write_wav(path: Path, samples: "np.ndarray",
              sample_rate: int = SAMPLE_RATE) -> Path:
    """Write mono float32 samples as 16-bit PCM.

    Plain `wave` rather than another dependency: the rest of the pipeline
    reads audio through ffmpeg anyway, and this is the one format it never has
    to convert first.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0) * 32767
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(int(sample_rate))
        handle.writeframes(pcm.astype("<i2").tobytes())
    return path


def shift(segments: list[TranscriptSegment], offset: float) -> list[TranscriptSegment]:
    """Move segment and word times by `offset` seconds.

    Each chunk is transcribed as its own small audio file, so Whisper reports
    times from zero. Everything downstream - segmentation, alignment to the
    board, the chapter links - works in lecture time, so the offset has to be
    applied here and cannot be applied twice.
    """
    moved = []
    for segment in segments:
        moved.append(TranscriptSegment(
            text=segment.text,
            start=segment.start + offset,
            end=segment.end + offset,
            source=segment.source,
            confidence=segment.confidence,
            words=[TimedWord(text=word.text, start=word.start + offset,
                             end=word.end + offset, exact=word.exact)
                   for word in segment.words],
        ))
    return moved


def speech_transcriber(config, device: str = "cpu") -> Callable:
    """The default transcriber: the Phase 1 speech expert, a chunk at a time."""
    from lecturelens.experts.speech import SpeechExpert

    expert = SpeechExpert.from_config(config, device=device)

    def transcribe(path: Path, offset: float) -> list[TranscriptSegment]:
        output = expert.process(path)
        segments = []
        for raw in output.meta.get("segments", []):
            segment = TranscriptSegment.from_dict(raw)
            segment.source = "live_whisper"
            segments.append(segment)
        return shift(segments, offset)

    return transcribe


# --------------------------------------------------------------- the session

@dataclass
class LiveChunk:
    """One slice of the class as captured."""

    index: int
    start: float
    end: float
    audio_path: str
    frames: int = 0
    keyframes: int = 0
    segments: int = 0
    failed: bool = False


@dataclass
class LiveSession:
    """Captures a class in chunks and keeps a cache directory up to date.

    The screen is sampled on a timer inside the audio loop rather than on its
    own thread. One loop is easier to reason about and to test, and the cost is
    that a screenshot can be a few hundred milliseconds late, which does not
    matter when the board changes every minute or two.
    """

    cache_dir: Path
    audio: AudioSource
    screen: ScreenSource | None
    transcriber: Callable[[Path, float], list[TranscriptSegment]]
    chunk_seconds: float = 60.0
    screen_interval: float = 5.0
    update_every_seconds: float = 300.0
    sigma: float = 2.0
    floor: float = 0.02
    min_gap_seconds: float = 10.0
    max_gap_seconds: float = 60.0
    roi: tuple[float, float, float, float] | None = None
    clock: Callable[[], float] = time.monotonic
    title: str = "Live class"

    segments: list[TranscriptSegment] = field(default_factory=list)
    keyframes: list[Keyframe] = field(default_factory=list)
    chunks: list[LiveChunk] = field(default_factory=list)
    elapsed: float = 0.0
    failures: int = 0

    _scores: deque = field(default_factory=lambda: deque(maxlen=WINDOW_SAMPLES),
                           repr=False)
    _held_frame: Any = field(default=None, repr=False)
    _held_gray: Any = field(default=None, repr=False)
    _held_time: float = 0.0
    # Zero, not negative infinity: the gap rules measure from the start of the
    # class. Seeding this in the far past made the elapsed gap enormous on the
    # very first comparison, so every class opened with a keyframe of its
    # second screenshot - before the window had warmed up, and before there was
    # anything on the board worth keeping.
    _last_saved: float = 0.0
    _last_update: float = 0.0

    def __post_init__(self) -> None:
        self.cache_dir = Path(self.cache_dir)
        self.audio_dir = self.cache_dir / "live_audio"
        self.frame_dir = self.cache_dir / "keyframes"
        for directory in (self.audio_dir, self.frame_dir):
            directory.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------ the screen

    @property
    def threshold(self) -> float:
        """What counts as a board change, from the recent past only.

        Returns infinity until the window has warmed up: better to save no
        keyframe on a guess than to fill the first minute with noise. The
        periodic rule still guarantees the board is observed meanwhile.
        """
        if len(self._scores) < WARMUP_SAMPLES:
            return float("inf")
        return adaptive_threshold(list(self._scores), self.sigma, self.floor)

    def consider_frame(self, frame, timestamp: float) -> Keyframe | None:
        """Hold a frame, and keep the previous one if the board just changed.

        This is the Phase 2 rule, unchanged: the frame worth keeping is the one
        *before* a change, because that is when the board is at its fullest.
        On a stream there is no rewinding, so exactly one frame is held back.

        Two guards shape what actually gets saved. A change within
        `min_gap_seconds` of the last keyframe is dropped, which both honours
        the offline minimum gap and stands in for the peak-finding live cannot
        do - one wipe spanning two samples yields one keyframe, not two. And if
        nothing has been saved for `max_gap_seconds`, the held frame is saved
        anyway, so a long quiet stretch still leaves a record of the board.
        """
        gray = _prepare_for_ssim(frame, self.roi)
        kept = None

        if self._held_gray is not None:
            score = change_score(self._held_gray, gray)
            limit = self.threshold
            self._scores.append(score)
            if score >= limit and self._held_time - self._last_saved >= self.min_gap_seconds:
                kept = self._save(self._held_frame, self._held_time, score,
                                  "board_change")
            elif self._held_time - self._last_saved >= self.max_gap_seconds:
                kept = self._save(self._held_frame, self._held_time, score,
                                  "gap_fill")

        self._held_frame = frame
        self._held_gray = gray
        self._held_time = timestamp
        return kept

    def _save(self, frame, timestamp: float, score: float, reason: str) -> Keyframe:
        import cv2

        index = len(self.keyframes)
        path = self.frame_dir / f"kf_{index:03d}_{int(timestamp):06d}s.png"
        cv2.imwrite(str(path), frame)
        keyframe = Keyframe(index=index, timestamp=float(timestamp),
                            path=str(path), change_score=round(float(score), 4),
                            reason=reason)
        self.keyframes.append(keyframe)
        self._last_saved = timestamp
        log.info("live board %d at %s (%s, change %.3f)", index,
                 format_timestamp(timestamp), reason, score)
        return keyframe

    def finish_screen(self) -> Keyframe | None:
        """Keep the last held frame when the class ends.

        Without this the final board state - often the summary slide - is the
        one frame never saved, because no change ever follows it.
        """
        if self._held_frame is None:
            return None
        kept = self._save(self._held_frame, self._held_time, 0.0, "final_state")
        self._held_frame = self._held_gray = None
        return kept

    # ------------------------------------------------------------- one chunk

    def capture_chunk(self) -> LiveChunk:
        """Record one chunk of audio, sampling the screen as it goes."""
        index = len(self.chunks)
        start = self.elapsed
        slices: list[np.ndarray] = []
        frames = kept = 0

        # Audio is recorded in screen-interval pieces so the screen can be
        # sampled between them, then joined. The stream stays open throughout,
        # so the joined audio has no gaps at the seams.
        pieces = max(1, int(round(self.chunk_seconds / max(0.5, self.screen_interval))))
        piece_seconds = self.chunk_seconds / pieces
        for piece in range(pieces):
            slices.append(self.audio.record(piece_seconds))
            if self.screen is not None:
                frames += 1
                at = start + (piece + 1) * piece_seconds
                if self.consider_frame(self.screen.grab(), at):
                    kept += 1

        samples = np.concatenate(slices) if slices else np.zeros(0, dtype=np.float32)
        audio_path = write_wav(
            self.audio_dir / f"chunk_{index:04d}.wav", samples,
            getattr(self.audio, "sample_rate", SAMPLE_RATE),
        )
        self.elapsed = start + self.chunk_seconds
        chunk = LiveChunk(index=index, start=start, end=self.elapsed,
                          audio_path=str(audio_path), frames=frames,
                          keyframes=kept)
        self.chunks.append(chunk)

        try:
            new = self.transcriber(audio_path, start)
        except Exception:                              # noqa: BLE001
            # One bad chunk should cost a minute of transcript, not the class.
            log.exception("live: chunk %d failed to transcribe", index)
            chunk.failed = True
            self.failures += 1
            new = []
        self.segments.extend(new)
        chunk.segments = len(new)

        log.info("live: chunk %d (%s-%s), %d segments, %d boards", index,
                 format_timestamp(chunk.start), format_timestamp(chunk.end),
                 len(new), kept)
        return chunk

    # ------------------------------------------------------------ the output

    def write_artefacts(self, video_id: str) -> dict:
        """Write what has been captured in the shape the offline stages make.

        `ingest.json`, `transcribe.json` and `keyframes.json` are exactly the
        files the Phase 1 and 2 stages would have written, so every stage from
        `clean` onward runs on a live class without knowing it is one.
        """
        total = max(self.elapsed,
                    self.segments[-1].end if self.segments else 0.0)
        confidences = [s.confidence for s in self.segments] or [0.0]
        artefacts = {
            "ingest": {
                "source": f"live:{video_id}",
                "kind": "live",
                "video_id": video_id,
                "metadata": {"title": self.title, "channel": "Live capture",
                             "description": "", "tags": [],
                             "duration": round(total, 2)},
                "reference_chapters": [],
                "audio_path": None,
                "route": "live",
            },
            "transcribe": {
                "modality": "speech",
                "content": " ".join(s.text for s in self.segments).strip(),
                "confidence": round(float(np.mean(confidences)), 4),
                "start": self.segments[0].start if self.segments else 0.0,
                "end": self.segments[-1].end if self.segments else 0.0,
                "meta": {
                    "segments": dump(self.segments),
                    "source": "live_whisper",
                    "chunks": len(self.chunks),
                    "failed_chunks": self.failures,
                },
            },
            "keyframes": {
                "video_path": None,
                "keyframes": [k.to_dict() for k in self.keyframes],
                "stats": {
                    "video": f"live:{video_id}",
                    "fps": round(1.0 / self.screen_interval, 4) if self.screen_interval else 0.0,
                    "duration": round(total, 2),
                    "samples": sum(c.frames for c in self.chunks),
                    "keyframes": len(self.keyframes),
                    "live": True,
                },
            },
        }
        for name, payload in artefacts.items():
            (self.cache_dir / f"{name}.json").write_text(
                json.dumps(payload, indent=2, default=str), encoding="utf-8")
        return artefacts

    def due_for_update(self) -> bool:
        """Has enough class gone by to be worth refreshing the notes?"""
        return self.elapsed - self._last_update >= self.update_every_seconds

    def mark_updated(self) -> None:
        self._last_update = self.elapsed

    # ---------------------------------------------------------------- the run

    def run(self, duration: float | None = None,
            on_update: Callable[["LiveSession"], Any] | None = None,
            should_stop: Callable[[], bool] | None = None) -> dict:
        """Capture until `duration` seconds of class have gone by.

        `on_update` is called when the refresh interval comes round, and once
        more at the end. It is where the caller re-runs the stages; this object
        only captures and writes, so it never needs to know what a note is.
        """
        started = self.clock()
        try:
            while duration is None or self.elapsed < duration:
                if should_stop is not None and should_stop():
                    log.info("live: stopping on request")
                    break
                self.capture_chunk()
                if self.due_for_update():
                    self.mark_updated()
                    if on_update:
                        on_update(self)
        except KeyboardInterrupt:
            log.info("live: stopped by Ctrl-C after %s",
                     format_timestamp(self.elapsed))
        finally:
            self.finish_screen()
            self.close()

        if on_update:
            on_update(self)
        return {
            "chunks": len(self.chunks),
            "segments": len(self.segments),
            "keyframes": len(self.keyframes),
            "elapsed": round(self.elapsed, 2),
            "wall_seconds": round(self.clock() - started, 2),
            "failed_chunks": self.failures,
        }

    def close(self) -> None:
        for source in (self.audio, self.screen):
            if source is not None:
                try:
                    source.close()
                except Exception:                      # noqa: BLE001
                    log.debug("closing %r failed", source, exc_info=True)


def session_from_config(config, cache_dir: Path, *, device: str = "cpu",
                        title: str = "Live class",
                        with_screen: bool = True,
                        audio: AudioSource | None = None,
                        screen: ScreenSource | None = None,
                        transcriber: Callable | None = None) -> LiveSession:
    """Build a session from `config.yaml`, opening the real devices by default.

    `with_screen=False` captures audio only, which is the sensible fallback
    when the class is audio-first or the screen cannot be grabbed.
    """
    if screen is None and with_screen:
        screen = MonitorScreen(int(config.get("live.monitor", 1)))
    return LiveSession(
        cache_dir=cache_dir,
        audio=audio or LoopbackAudio(),
        screen=screen if with_screen else None,
        transcriber=transcriber or speech_transcriber(config, device=device),
        chunk_seconds=float(config.get("live.chunk_seconds", 60)),
        screen_interval=float(config.get("live.screen_capture_interval", 5.0)),
        update_every_seconds=float(config.get("live.update_every_seconds", 300)),
        sigma=float(config.get("keyframes.adaptive_sigma", 2.0)),
        min_gap_seconds=float(config.get("keyframes.min_gap_seconds", 10)),
        max_gap_seconds=float(config.get("keyframes.max_gap_seconds", 60)),
        title=title,
    )
