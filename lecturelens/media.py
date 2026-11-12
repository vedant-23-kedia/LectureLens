"""Locating ffmpeg.

ffmpeg is needed to convert downloaded audio to 16 kHz mono WAV for Whisper, to
pull audio out of uploaded video files, and by yt-dlp to merge separate video
and audio streams for the Phase 2 keyframe branch.

Installing it system-wide on Windows means an admin step and a PATH edit, so we
fall back to pip-installed binaries. Resolution order:

1. a real ffmpeg on PATH - usually newer, and users expect their own install
   to be used
2. `static-ffmpeg`, which ships **both ffmpeg and ffprobe**
3. `imageio-ffmpeg`, which ships ffmpeg only

The distinction in (2) vs (3) matters: yt-dlp's post-processing refuses to run
without ffprobe as well, so an ffmpeg-only install is enough to convert a file
we already have but not enough to download and remux one.
"""

from __future__ import annotations

import functools
import logging
import shutil
from pathlib import Path

log = logging.getLogger(__name__)


class FFmpegMissing(RuntimeError):
    """No ffmpeg anywhere - neither on PATH nor pip-installed."""


@functools.lru_cache(maxsize=1)
def ffmpeg_path() -> str:
    """Absolute path to an ffmpeg executable. Raises FFmpegMissing if none."""
    system = shutil.which("ffmpeg")
    if system:
        log.debug("using system ffmpeg at %s", system)
        return system

    try:
        from static_ffmpeg import run

        ffmpeg, _ = run.get_or_fetch_platform_executables_else_raise()
        log.debug("using static-ffmpeg at %s", ffmpeg)
        return ffmpeg
    except Exception:
        pass

    try:
        import imageio_ffmpeg

        bundled = imageio_ffmpeg.get_ffmpeg_exe()
        log.debug("using imageio-ffmpeg at %s", bundled)
        return bundled
    except Exception as exc:
        raise FFmpegMissing(
            "ffmpeg not found. Either install it and put it on PATH, or "
            "`pip install static-ffmpeg` for a bundled build."
        ) from exc


@functools.lru_cache(maxsize=1)
def ffprobe_path() -> str | None:
    """Absolute path to ffprobe, or None.

    yt-dlp needs this in addition to ffmpeg; conversion of a local file does not.
    """
    system = shutil.which("ffprobe")
    if system:
        return system

    try:
        from static_ffmpeg import run

        _, ffprobe = run.get_or_fetch_platform_executables_else_raise()
        return ffprobe
    except Exception:
        pass

    # Some builds place ffprobe beside ffmpeg even when the package does not
    # expose it directly.
    try:
        sibling = Path(ffmpeg_path()).with_name(
            "ffprobe" + Path(ffmpeg_path()).suffix
        )
        return str(sibling) if sibling.exists() else None
    except FFmpegMissing:
        return None


def ffmpeg_available() -> bool:
    try:
        ffmpeg_path()
        return True
    except FFmpegMissing:
        return False


def ffmpeg_directory() -> str:
    """The folder holding ffmpeg, which is what yt-dlp's ffmpeg_location wants.

    Prefers a directory that also contains ffprobe, since yt-dlp checks for
    both there and refuses to post-process if either is missing.
    """
    probe = ffprobe_path()
    if probe:
        probe_dir = Path(probe).parent
        if probe_dir == Path(ffmpeg_path()).parent:
            return str(probe_dir)
    return str(Path(ffmpeg_path()).parent)


def clear_cache() -> None:
    """Reset the resolution caches - used by tests."""
    ffmpeg_path.cache_clear()
    ffprobe_path.cache_clear()


# --------------------------------------------------------------- audio decoding

TARGET_SAMPLE_RATE = 16000


def to_wav_16k_mono(path: str | Path, out_dir: Path | None = None) -> Path:
    """Convert any audio/video file to 16 kHz mono 16-bit WAV with ffmpeg.

    Returns the input unchanged if it already is one. 16 kHz mono is what
    Whisper works in, so converting once here avoids a second resample later.
    """
    import subprocess
    import wave

    path = Path(path)
    if path.suffix.lower() == ".wav":
        try:
            with wave.open(str(path), "rb") as handle:
                if (
                    handle.getframerate() == TARGET_SAMPLE_RATE
                    and handle.getnchannels() == 1
                    and handle.getsampwidth() == 2
                ):
                    return path
        except (wave.Error, EOFError):
            pass   # not a PCM wave file after all; let ffmpeg deal with it

    out_dir = Path(out_dir) if out_dir else path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{path.stem}.16k.wav"
    if target.exists():
        return target

    log.info("converting %s to 16 kHz mono wav", path.name)
    command = [
        ffmpeg_path(), "-y", "-loglevel", "error",
        "-i", str(path),
        "-vn", "-ac", "1", "-ar", str(TARGET_SAMPLE_RATE),
        "-acodec", "pcm_s16le",
        str(target),
    ]
    try:
        subprocess.run(command, check=True, capture_output=True)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"ffmpeg could not decode {path.name}: "
            f"{exc.stderr.decode(errors='replace')[:400]}"
        ) from exc
    return target


def decode_audio(path: str | Path, out_dir: Path | None = None):
    """Read an audio file as a mono float32 numpy array at 16 kHz.

    faster-whisper would otherwise decode the file itself through PyAV, whose
    current release dropped a keyword argument faster-whisper still passes
    (`av.open(..., metadata_errors=...)`), and no PyAV old enough to accept it
    has a wheel for this Python. Decoding here sidesteps that entirely: we
    already have ffmpeg, the file is plain PCM afterwards, and `transcribe()`
    takes an array just as happily as a path.
    """
    import wave

    import numpy as np

    wav_path = to_wav_16k_mono(path, out_dir=out_dir)
    with wave.open(str(wav_path), "rb") as handle:
        frames = handle.readframes(handle.getnframes())
        channels = handle.getnchannels()

    samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:   # defensive: ffmpeg was asked for mono
        samples = samples.reshape(-1, channels).mean(axis=1)
    return samples
