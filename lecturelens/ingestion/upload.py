"""Reading a lecture from a local file.

Three kinds of input, decided by extension:

- video (.mp4, .mkv, .webm, .avi, .mov) - audio is extracted for the speech
  expert, and the file itself feeds the Phase 2 keyframe branch
- audio (.wav, .mp3, .m4a, .flac, .ogg) - goes straight to the speech expert
- transcript (.vtt, .srt, .txt) - already text, so the speech expert is skipped
  entirely and we parse timings out of the file

A .txt transcript has no timings at all. Rather than refuse it, we spread an
estimated reading rate across the words and mark the words inexact, so notes
still work while anything timestamp-critical can tell the difference.
"""

from __future__ import annotations

import logging
import re
import subprocess
from pathlib import Path

from lecturelens.media import FFmpegMissing, ffmpeg_path
from lecturelens.schema import TranscriptSegment

log = logging.getLogger(__name__)

VIDEO_EXTS = {".mp4", ".mkv", ".webm", ".avi", ".mov"}
AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus"}
TRANSCRIPT_EXTS = {".vtt", ".srt", ".txt"}

# Average speaking rate for lectures, used only for .txt input with no timings.
WORDS_PER_SECOND = 2.5


def classify(path: str | Path) -> str:
    """-> 'video' | 'audio' | 'transcript'."""
    suffix = Path(path).suffix.lower()
    if suffix in VIDEO_EXTS:
        return "video"
    if suffix in AUDIO_EXTS:
        return "audio"
    if suffix in TRANSCRIPT_EXTS:
        return "transcript"
    raise ValueError(
        f"unsupported file type {suffix!r}; expected one of "
        f"{sorted(VIDEO_EXTS | AUDIO_EXTS | TRANSCRIPT_EXTS)}"
    )


def extract_audio(video_path: str | Path, out_dir: Path, sample_rate: int = 16000) -> Path:
    """Pull a 16 kHz mono WAV out of a video with ffmpeg."""
    video_path = Path(video_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{video_path.stem}.wav"
    if target.exists():
        log.info("reusing extracted audio %s", target)
        return target

    command = [
        ffmpeg_path(), "-y", "-loglevel", "error",
        "-i", str(video_path),
        "-vn", "-ac", "1", "-ar", str(sample_rate),
        str(target),
    ]
    log.info("extracting audio from %s", video_path.name)
    try:
        subprocess.run(command, check=True, capture_output=True)
    except (FileNotFoundError, FFmpegMissing) as exc:
        raise RuntimeError(
            "ffmpeg is required to read audio out of video files; "
            "install it on PATH or `pip install imageio-ffmpeg`"
        ) from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"ffmpeg failed on {video_path.name}: {exc.stderr.decode(errors='replace')}"
        ) from exc
    return target


# --------------------------------------------------------------- transcripts

_VTT_TIME = re.compile(
    r"(\d{1,2}):(\d{2}):(\d{2})[.,](\d{1,3})\s*-->\s*"
    r"(\d{1,2}):(\d{2}):(\d{2})[.,](\d{1,3})"
)
# SRT and some VTT files use M:SS.mmm without the hour field.
_SHORT_TIME = re.compile(
    r"(\d{1,2}):(\d{2})[.,](\d{1,3})\s*-->\s*(\d{1,2}):(\d{2})[.,](\d{1,3})"
)
_TAG = re.compile(r"<[^>]+>")


def parse_transcript_file(path: str | Path) -> list[TranscriptSegment]:
    path = Path(path)
    suffix = path.suffix.lower()
    text = path.read_text(encoding="utf-8", errors="replace")
    if suffix in (".vtt", ".srt"):
        return _parse_cue_file(text, source=suffix.lstrip("."))
    return _parse_plain_text(text)


def _parse_cue_file(text: str, source: str) -> list[TranscriptSegment]:
    """Parse WebVTT or SRT cues.

    Written by hand rather than via webvtt-py because the same few lines handle
    both formats, and auto-generated YouTube VTT needs the inline <c> karaoke
    tags stripped either way.
    """
    segments: list[TranscriptSegment] = []
    current: tuple[float, float] | None = None
    buffer: list[str] = []

    def flush() -> None:
        if current is None:
            return
        body = _TAG.sub(" ", " ".join(buffer))
        body = re.sub(r"\s+", " ", body).strip()
        if body:
            segments.append(
                TranscriptSegment(
                    text=body, start=current[0], end=current[1], source=source
                )
            )

    for raw in text.splitlines():
        line = raw.strip()
        if "-->" in line:
            flush()
            buffer = []
            current = _parse_time_range(line)
            continue
        if not line:
            flush()
            buffer = []
            current = None
            continue
        if current is None:
            continue   # headers, cue numbers, WEBVTT metadata
        buffer.append(line)
    flush()

    if not segments:
        raise ValueError(f"no cues found in the {source} file")

    # Auto-generated YouTube VTT repeats each line as a rolling caption; drop a
    # cue whose text is already contained in the one before it.
    deduped: list[TranscriptSegment] = []
    for seg in sorted(segments, key=lambda s: s.start):
        if deduped and seg.text in deduped[-1].text:
            continue
        if deduped and deduped[-1].text in seg.text and seg.start - deduped[-1].start < 2:
            deduped[-1] = seg
            continue
        deduped.append(seg)
    return deduped


def _parse_time_range(line: str) -> tuple[float, float]:
    match = _VTT_TIME.search(line)
    if match:
        g = [int(x) for x in match.groups()]
        start = g[0] * 3600 + g[1] * 60 + g[2] + _ms(match.group(4))
        end = g[4] * 3600 + g[5] * 60 + g[6] + _ms(match.group(8))
        return start, end
    match = _SHORT_TIME.search(line)
    if match:
        g = [int(x) for x in match.groups()]
        start = g[0] * 60 + g[1] + _ms(match.group(3))
        end = g[3] * 60 + g[4] + _ms(match.group(6))
        return start, end
    raise ValueError(f"could not parse cue timing: {line!r}")


def _ms(fraction: str) -> float:
    """'5' -> 0.5, '05' -> 0.05, '500' -> 0.5 - pad to milliseconds."""
    return int(fraction.ljust(3, "0")) / 1000.0


def _parse_plain_text(text: str) -> list[TranscriptSegment]:
    """A .txt transcript: no timings, so estimate from a speaking rate.

    Split on blank lines where present so paragraph boundaries survive as
    segment boundaries; otherwise treat the whole file as one segment.
    """
    chunks = [c.strip() for c in re.split(r"\n\s*\n", text) if c.strip()]
    if not chunks:
        raise ValueError("the .txt transcript is empty")

    segments: list[TranscriptSegment] = []
    cursor = 0.0
    for chunk in chunks:
        body = re.sub(r"\s+", " ", chunk)
        duration = max(1.0, len(body.split()) / WORDS_PER_SECOND)
        segments.append(
            TranscriptSegment(
                text=body,
                start=cursor,
                end=cursor + duration,
                source="txt",
                confidence=0.5,   # the text is fine; the timings are invented
            )
        )
        cursor += duration
    log.warning(
        "%s has no timestamps; times are estimated at %.1f words/second",
        "plain-text transcript", WORDS_PER_SECOND,
    )
    return segments
