"""Tests for live capture.

Live mode is the one part of the pipeline that cannot be checked by running it
on the standard test lecture: it reads a sound device and a screen that only
exist while a real class is playing. So the two sources and the transcriber are
protocols, and these tests drive a whole class through fakes - silence, a
scripted sequence of screens, a transcriber that invents a sentence per chunk -
with a clock that never actually waits.

What that does and does not prove: the chunking, the time offsets, the board
change rule, the warm-up, the gap rules, the artefact shapes and the failure
handling are all covered here. Whether `soundcard` really returns the system's
output on this machine is not, and cannot be, until a class is held.
"""

from __future__ import annotations

import json
import wave

import numpy as np
import pytest

from lecturelens.ingestion import live
from lecturelens.schema import TimedWord, TranscriptSegment


# ------------------------------------------------------------------- fakes

class FakeAudio:
    """Silence, by the second, counting what was asked for."""

    def __init__(self, sample_rate=16000):
        self.sample_rate = sample_rate
        self.requests: list[float] = []
        self.closed = False

    def record(self, seconds):
        self.requests.append(seconds)
        return np.zeros(int(seconds * self.sample_rate), dtype=np.float32)

    def close(self):
        self.closed = True


class FakeScreen:
    """Returns prepared frames in order, repeating the last one forever."""

    def __init__(self, frames):
        self.frames = list(frames)
        self.grabs = 0
        self.closed = False

    def grab(self):
        frame = self.frames[min(self.grabs, len(self.frames) - 1)]
        self.grabs += 1
        return frame

    def close(self):
        self.closed = True


def board(fill: int, *, size=(120, 160)) -> np.ndarray:
    """A flat grey frame. Different fills are wholly different boards."""
    return np.full((*size, 3), fill, dtype=np.uint8)


def noisy(fill: int, *, seed=0, size=(120, 160)) -> np.ndarray:
    """A frame that differs from its neighbours only slightly."""
    rng = np.random.default_rng(seed)
    frame = board(fill, size=size).astype(np.int16)
    frame += rng.integers(-2, 3, frame.shape, dtype=np.int16)
    return np.clip(frame, 0, 255).astype(np.uint8)


def counting_transcriber(words_per_chunk=3):
    """A transcriber that reports where in the chunk it thinks it is.

    Deliberately returns times from zero, like Whisper does on a chunk file,
    so the offsetting is actually under test.
    """
    def transcribe(path, offset):
        return live.shift([
            TranscriptSegment(
                text=f"sentence {i} of {path.stem}", start=float(i * 2),
                end=float(i * 2 + 2), source="whisper",
                words=[TimedWord(f"w{i}", float(i * 2), float(i * 2 + 1), True)],
            )
            for i in range(words_per_chunk)
        ], offset)
    return transcribe


def make_session(tmp_path, *, frames=None, audio=None, transcriber=None, **kwargs):
    options = dict(chunk_seconds=20.0, screen_interval=5.0,
                   update_every_seconds=40.0, clock=lambda: 0.0)
    options.update(kwargs)
    return live.LiveSession(
        cache_dir=tmp_path,
        audio=audio or FakeAudio(),
        screen=FakeScreen(frames) if frames is not None else None,
        transcriber=transcriber or counting_transcriber(),
        **options,
    )


# ------------------------------------------------------------------ the wav

def test_written_audio_is_16_bit_mono_at_the_source_rate(tmp_path):
    path = live.write_wav(tmp_path / "a.wav", np.zeros(1600, np.float32), 16000)
    with wave.open(str(path)) as handle:
        assert handle.getnchannels() == 1
        assert handle.getsampwidth() == 2
        assert handle.getframerate() == 16000
        assert handle.getnframes() == 1600


def test_samples_beyond_the_range_are_clipped_not_wrapped(tmp_path):
    """Without the clip, +1.5 wraps to a loud negative spike - audible, and
    enough to confuse the voice-activity filter."""
    path = live.write_wav(tmp_path / "a.wav",
                          np.array([1.5, -1.5], dtype=np.float32), 16000)
    with wave.open(str(path)) as handle:
        pcm = np.frombuffer(handle.readframes(2), dtype="<i2")
    assert pcm[0] > 32000 and pcm[1] < -32000


# ------------------------------------------------------------- the offsets

def test_chunk_times_are_shifted_into_lecture_time(tmp_path):
    session = make_session(tmp_path)
    session.capture_chunk()
    session.capture_chunk()

    first, second = session.chunks
    assert (first.start, first.end) == (0.0, 20.0)
    assert (second.start, second.end) == (20.0, 40.0)
    # The transcriber returned 0,2,4 both times; the second chunk must land
    # after the first rather than on top of it.
    assert [s.start for s in session.segments] == [0.0, 2.0, 4.0, 20.0, 22.0, 24.0]


def test_word_times_are_shifted_too(tmp_path):
    """Cross-modal alignment uses word times, so an unshifted word would point
    at the wrong board."""
    session = make_session(tmp_path)
    session.capture_chunk()
    session.capture_chunk()
    assert session.segments[-1].words[0].start == 24.0


def test_shift_leaves_the_original_segments_alone():
    original = TranscriptSegment("hi", 1.0, 2.0,
                                 words=[TimedWord("hi", 1.0, 2.0, True)])
    moved = live.shift([original], 100.0)
    assert moved[0].start == 101.0
    assert original.start == 1.0
    assert original.words[0].start == 1.0


def test_a_chunk_of_audio_is_recorded_in_screen_sized_pieces(tmp_path):
    """So the screen can be sampled without closing the audio stream."""
    audio = FakeAudio()
    session = make_session(tmp_path, audio=audio, frames=[board(10)],
                           chunk_seconds=20.0, screen_interval=5.0)
    session.capture_chunk()
    assert audio.requests == [5.0, 5.0, 5.0, 5.0]
    assert session.screen.grabs == 4


def test_the_joined_audio_is_the_full_chunk_length(tmp_path):
    session = make_session(tmp_path, chunk_seconds=20.0, screen_interval=5.0)
    chunk = session.capture_chunk()
    with wave.open(chunk.audio_path) as handle:
        assert handle.getnframes() == 20 * 16000


# -------------------------------------------------------- the board changes

def test_nothing_is_saved_before_the_window_warms_up(tmp_path):
    """The threshold is computed from recent scores; with three of them it
    would be noise, so it refuses to fire rather than guess."""
    session = make_session(tmp_path, max_gap_seconds=1e9)
    for i in range(4):
        session.consider_frame(board(10 + i * 50), float(i))
    assert session.keyframes == []


def test_a_real_change_is_caught_once_the_window_has_warmed_up(tmp_path):
    session = make_session(tmp_path, max_gap_seconds=1e9, min_gap_seconds=0.0)
    # A quiet stretch of near-identical frames, to warm the window up.
    for i in range(live.WARMUP_SAMPLES + 2):
        session.consider_frame(noisy(60, seed=i), float(i))
    assert session.keyframes == []

    session.consider_frame(board(220), 100.0)
    assert len(session.keyframes) == 1


def test_the_frame_before_the_change_is_the_one_kept(tmp_path):
    """The Phase 2 rule: the full board is the frame before the wipe."""
    session = make_session(tmp_path, max_gap_seconds=1e9, min_gap_seconds=0.0)
    for i in range(live.WARMUP_SAMPLES + 2):
        session.consider_frame(noisy(60, seed=i), float(i))
    last_quiet = 13.0
    session.consider_frame(noisy(60, seed=99), last_quiet)
    session.consider_frame(board(230), 14.0)

    assert session.keyframes[0].timestamp == last_quiet


def test_a_change_too_soon_after_the_last_keyframe_is_suppressed(tmp_path):
    """One wipe spans two samples. Offline, peak-finding picks the better of
    them; live cannot see the next sample, so the minimum gap does that job."""
    session = make_session(tmp_path, max_gap_seconds=1e9, min_gap_seconds=10.0)
    for i in range(live.WARMUP_SAMPLES + 2):
        session.consider_frame(noisy(60, seed=i), float(i))
    session.consider_frame(board(230), 20.0)
    session.consider_frame(board(20), 22.0)      # the other half of the wipe
    assert len(session.keyframes) == 1


def test_a_long_quiet_stretch_still_gets_a_keyframe(tmp_path):
    """Change detection alone left gaps of several minutes on the reference
    lectures, so the board is recorded periodically regardless."""
    session = make_session(tmp_path, max_gap_seconds=30.0)
    for i in range(10):
        session.consider_frame(noisy(60, seed=i), float(i * 10))
    reasons = [k.reason for k in session.keyframes]
    assert "gap_fill" in reasons


def test_the_last_board_of_the_class_is_saved(tmp_path):
    """Nothing ever follows the final slide, so no change marks it."""
    session = make_session(tmp_path, frames=[board(10)])
    session.consider_frame(board(10), 5.0)
    assert session.keyframes == []
    kept = session.finish_screen()
    assert kept is not None and kept.reason == "final_state"


def test_finishing_twice_does_not_save_the_frame_twice(tmp_path):
    session = make_session(tmp_path)
    session.consider_frame(board(10), 5.0)
    session.finish_screen()
    assert session.finish_screen() is None
    assert len(session.keyframes) == 1


def test_keyframe_images_are_actually_written(tmp_path):
    session = make_session(tmp_path)
    session.consider_frame(board(10), 5.0)
    keyframe = session.finish_screen()
    from pathlib import Path
    assert Path(keyframe.path).exists()


# ----------------------------------------------------------- the artefacts

def test_artefacts_match_the_shape_the_offline_stages_write(tmp_path):
    """Live writes ingest/transcribe/keyframes itself, so every stage from
    `clean` onward runs unchanged. If these keys drift, the stages break."""
    session = make_session(tmp_path, frames=[board(10)])
    session.capture_chunk()
    session.finish_screen()
    artefacts = session.write_artefacts("monday")

    assert set(artefacts["ingest"]) >= {
        "source", "kind", "video_id", "metadata", "audio_path", "route"}
    assert set(artefacts["transcribe"]) == {
        "modality", "content", "confidence", "start", "end", "meta"}
    assert artefacts["transcribe"]["meta"]["segments"]
    assert set(artefacts["keyframes"]) == {"video_path", "keyframes", "stats"}
    assert set(artefacts["keyframes"]["keyframes"][0]) == {
        "index", "timestamp", "path", "change_score", "reason"}


def test_artefacts_are_written_where_the_stages_look_for_them(tmp_path):
    session = make_session(tmp_path)
    session.capture_chunk()
    session.write_artefacts("monday")
    for name in ("ingest", "transcribe", "keyframes"):
        assert json.loads((tmp_path / f"{name}.json").read_text())


def test_the_transcript_segments_round_trip(tmp_path):
    """The stages rebuild TranscriptSegment from this, so it has to survive."""
    session = make_session(tmp_path)
    session.capture_chunk()
    written = session.write_artefacts("monday")
    rebuilt = [TranscriptSegment.from_dict(s)
               for s in written["transcribe"]["meta"]["segments"]]
    assert [s.start for s in rebuilt] == [s.start for s in session.segments]


def test_artefacts_can_be_written_before_anything_is_captured(tmp_path):
    """A class that is stopped in its first minute should not crash the run."""
    session = make_session(tmp_path)
    written = session.write_artefacts("monday")
    assert written["transcribe"]["content"] == ""
    assert written["keyframes"]["keyframes"] == []


# ------------------------------------------------------------- the whole run

def test_a_run_captures_for_the_requested_duration(tmp_path):
    session = make_session(tmp_path, chunk_seconds=20.0, frames=[board(10)])
    stats = session.run(duration=60)
    assert stats["chunks"] == 3
    assert stats["elapsed"] == 60.0
    assert session.audio.closed and session.screen.closed


def test_notes_are_refreshed_on_the_interval_and_once_at_the_end(tmp_path):
    """Forty seconds of refresh over a minute of class: one refresh during,
    one at the end."""
    session = make_session(tmp_path, chunk_seconds=20.0,
                           update_every_seconds=40.0)
    at: list[float] = []
    session.run(duration=60, on_update=lambda s: at.append(s.elapsed))
    assert at == [40.0, 60.0]


def test_a_run_with_no_duration_stops_when_asked(tmp_path):
    session = make_session(tmp_path, chunk_seconds=20.0)
    stops = iter([False, False, True])
    stats = session.run(duration=None, should_stop=lambda: next(stops))
    assert stats["chunks"] == 2


def test_one_chunk_that_fails_to_transcribe_costs_only_that_chunk(tmp_path):
    """A class is an hour of someone's time; one bad minute of audio should
    not throw the other fifty-nine away."""
    calls = {"n": 0}

    def flaky(path, offset):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("whisper fell over")
        return live.shift([TranscriptSegment("ok", 0.0, 1.0)], offset)

    session = make_session(tmp_path, transcriber=flaky, chunk_seconds=20.0)
    stats = session.run(duration=60)

    assert stats["failed_chunks"] == 1
    assert stats["chunks"] == 3
    assert len(session.segments) == 2
    assert [c.failed for c in session.chunks] == [False, True, False]


def test_a_failed_chunk_is_recorded_in_the_artefacts(tmp_path):
    def always_fails(path, offset):
        raise RuntimeError("no")

    session = make_session(tmp_path, transcriber=always_fails)
    session.capture_chunk()
    written = session.write_artefacts("monday")
    assert written["transcribe"]["meta"]["failed_chunks"] == 1


def test_an_audio_only_session_needs_no_screen(tmp_path):
    session = make_session(tmp_path, frames=None)
    stats = session.run(duration=40)
    assert stats["keyframes"] == 0
    assert stats["segments"] > 0


def test_closing_survives_a_source_that_raises(tmp_path):
    """Capture ends for bad reasons as often as good ones; a device that
    objects on the way out must not mask why the class stopped."""
    class Rude(FakeAudio):
        def close(self):
            raise OSError("device already gone")

    session = make_session(tmp_path, audio=Rude())
    assert session.run(duration=20)["chunks"] == 1


# ----------------------------------------------------- joining the pipeline

def test_the_refresh_skips_what_capture_already_wrote():
    """Re-running `ingest` would try to download a video that does not exist,
    and re-running `keyframes` would look for a video file."""
    from lecturelens.live_runner import CAPTURED, stages_for

    names = [s.name for s in stages_for(include_board=True)]
    assert not set(names) & set(CAPTURED)
    assert names[0] == "clean"


def test_the_in_class_refresh_leaves_the_slow_board_stages_out():
    """Reading the board takes minutes on a CPU. A refresh that outlasts its
    own interval would never finish before the next one began."""
    from lecturelens.live_runner import BOARD_STAGES, stages_for

    quick = {s.name for s in stages_for(include_board=False)}
    assert not quick & set(BOARD_STAGES)
    assert "notes" in quick


def test_the_refresh_clears_the_cache_first(tmp_path):
    """Every stage returns its cached result if one exists, which on a refresh
    would freeze the notes at what they said five minutes ago."""
    from types import SimpleNamespace

    from lecturelens.live_runner import refresh

    cleared: list[str] = []
    ctx = SimpleNamespace(
        results={"stale": True},
        cache=SimpleNamespace(clear=cleared.append),
    )
    stage = SimpleNamespace(name="clean", phase=1, description="",
                            implemented=True, run=lambda c: {"fresh": True})
    outcome = refresh(ctx, [stage])

    assert cleared == ["clean"]
    assert outcome["results"]["clean"] == {"fresh": True}
    assert "stale" not in ctx.results


def test_board_placeholders_satisfy_the_chain_without_reading_the_board():
    """Omitting the board stages from the refresh list is not enough to skip
    them: `align` falls back to computing `ocr_correct` itself, which is how
    the first live run crashed looking for a video file that never exists."""
    from types import SimpleNamespace

    from lecturelens.live_runner import board_placeholders

    saved: dict = {}
    ctx = SimpleNamespace(results={}, cache=SimpleNamespace(
        save=lambda name, payload: saved.__setitem__(name, payload)))
    board_placeholders(ctx)

    assert set(saved) == {"board_preprocess", "board_route", "ocr", "ocr_correct"}
    assert saved["ocr_correct"]["readings"] == []
    # Both the cache and ctx.results, or the chain recomputes from the video.
    assert ctx.results["ocr_correct"] is saved["ocr_correct"]


def test_placeholders_say_pending_rather_than_claiming_an_empty_board():
    """"Not read yet" and "read and found blank" are different facts, and the
    app shows a different message for each."""
    from types import SimpleNamespace

    from lecturelens.live_runner import board_placeholders

    ctx = SimpleNamespace(results={}, cache=SimpleNamespace(
        save=lambda name, payload: None))
    board_placeholders(ctx)
    for name in ("board_preprocess", "board_route", "ocr", "ocr_correct"):
        assert ctx.results[name]["stats"]["live_pending"] is True


def test_the_end_of_class_pass_clears_the_placeholders(tmp_path):
    """Otherwise the final notes would be built on the empty board results
    that were only ever meant to stand in during the class."""
    from types import SimpleNamespace

    from lecturelens.live_runner import refresh, stages_for

    cleared: list[str] = []
    ctx = SimpleNamespace(results={}, cache=SimpleNamespace(
        clear=cleared.append, save=lambda n, p: None))
    stages = [s for s in stages_for(include_board=True)
              if s.name in {"board_preprocess", "ocr_correct"}]
    refresh(ctx, [SimpleNamespace(name=s.name, phase=3, description="",
                                  implemented=True, run=lambda c: {})
                  for s in stages])
    assert set(cleared) == {"board_preprocess", "ocr_correct"}


def test_preprocessing_a_board_works_without_a_video_file(tmp_path, monkeypatch):
    """Live capture keeps only the saved PNGs - the frames in between were
    never recorded - so the lecturer-removal path has no video to sample."""
    import cv2
    import numpy as np

    from lecturelens.cache import Cache
    from lecturelens.config import load_config
    from lecturelens.stages.vision import stage_board_preprocess

    frame = np.full((200, 300, 3), 240, np.uint8)
    cv2.putText(frame, "E = mc2", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 1,
                (0, 0, 0), 2)
    keyframe_path = tmp_path / "kf_000.png"
    cv2.imwrite(str(keyframe_path), frame)

    cache = Cache(root=tmp_path / "cache", video_id="live", enabled=True)
    ctx = SimpleNamespaceCtx(
        config=load_config(), cache=cache, device="cpu",
        results={"keyframes": {
            "video_path": None,
            "keyframes": [{"index": 0, "timestamp": 10.0,
                           "path": str(keyframe_path),
                           "change_score": 0.5, "reason": "board_change"}],
            "stats": {"live": True},
        }},
    )

    result = stage_board_preprocess(ctx)
    assert result["stats"]["boards"] == 1
    assert result["stats"]["person_removed"] == 0     # no video to sample from
    from pathlib import Path
    assert Path(result["boards"][0]["path"]).exists()


class SimpleNamespaceCtx:
    """A pipeline context with only the fields the vision stages touch."""

    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)
        self.source = "live:test"
        self.output_dir = None
