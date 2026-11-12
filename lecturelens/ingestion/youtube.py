"""Getting a transcript out of a YouTube lecture.

Two routes, cheapest first:

1. `youtube-transcript-api` - the captions YouTube already has. Free and
   instant, but auto-generated captions have no punctuation and only
   chunk-level timings, so the cleaning stage has real work to do.
2. `yt-dlp` audio download -> faster-whisper. Slower, needs a model, but gives
   punctuation and exact word timestamps, and works when captions are absent or
   disabled.

Which route ran is recorded in each segment's `source`, because it changes how
much the downstream timings can be trusted.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

from lecturelens.media import ffmpeg_directory
from lecturelens.schema import TranscriptSegment

log = logging.getLogger(__name__)

_VIDEO_ID = re.compile(r"(?:v=|youtu\.be/|/shorts/|/embed/)([A-Za-z0-9_-]{11})")


class TranscriptUnavailable(RuntimeError):
    """No captions for this video (disabled, or none in the wanted language)."""


def is_youtube_url(source: str) -> bool:
    return bool(_VIDEO_ID.search(source)) and (
        "youtube.com" in source or "youtu.be" in source
    )


def extract_video_id(url: str) -> str:
    match = _VIDEO_ID.search(url)
    if not match:
        raise ValueError(f"not a YouTube URL: {url!r}")
    return match.group(1)


def _browser_cookie_options(cookies_from_browser: str | None) -> dict:
    """yt-dlp options for borrowing a browser's YouTube cookies.

    YouTube rate-limits unauthenticated requests per address and then demands
    "Sign in to confirm you're not a bot". Reusing the cookies of a browser
    already signed in is yt-dlp's supported way through that.
    """
    if not cookies_from_browser:
        return {}
    return {"cookiesfrombrowser": (cookies_from_browser,)}


def fetch_metadata(url: str, cookies_from_browser: str | None = None) -> dict:
    """Title, description, tags and chapters for a video, without downloading it.

    Two uses, both valuable and both free:

    - the title and tags name the subject, which becomes Whisper's domain prompt
      and fixes exactly the terms a general ASR model gets wrong
    - creator-authored chapters are *human ground truth* for topic
      segmentation, so our boundaries can be scored rather than eyeballed
    """
    try:
        import yt_dlp
    except ImportError:  # pragma: no cover - dependency guard
        log.warning("yt-dlp is not installed; no metadata available")
        return {}

    options = {"quiet": True, "no_warnings": True, "skip_download": True}
    options.update(_browser_cookie_options(cookies_from_browser))
    try:
        with yt_dlp.YoutubeDL(options) as ydl:
            info = ydl.extract_info(url, download=False)
    except Exception as exc:
        log.warning("could not fetch metadata: %s", exc)
        return {}

    chapters = [
        {
            "start": float(c["start_time"]),
            "end": float(c.get("end_time") or 0.0),
            "title": c.get("title", ""),
        }
        for c in (info.get("chapters") or [])
        if c.get("start_time") is not None
    ]
    if chapters:
        log.info("video has %d creator-authored chapters (usable as "
                 "segmentation ground truth)", len(chapters))

    return {
        "title": info.get("title") or "",
        "channel": info.get("channel") or "",
        "description": (info.get("description") or "")[:2000],
        "tags": list(info.get("tags") or [])[:30],
        "duration": info.get("duration"),
        "chapters": chapters,
    }


def fetch_captions(
    url: str, languages: tuple[str, ...] = ("en", "en-GB", "en-US")
) -> list[TranscriptSegment]:
    """Fetch YouTube's own captions, preferring manual over auto-generated.

    Manual captions are punctuated and better segmented, so they are worth
    preferring even though both routes work.
    """
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise TranscriptUnavailable("youtube-transcript-api is not installed") from exc

    video_id = extract_video_id(url)

    try:
        api = YouTubeTranscriptApi()
        # The 1.x API exposes .list(); 0.6.x used the classmethod
        # list_transcripts(). Support both so a pinned older install works.
        lister = getattr(api, "list", None)
        transcript_list = (
            lister(video_id) if lister else YouTubeTranscriptApi.list_transcripts(video_id)
        )

        try:
            transcript = transcript_list.find_manually_created_transcript(list(languages))
            kind = "manual"
        except Exception:
            transcript = transcript_list.find_generated_transcript(list(languages))
            kind = "generated"

        entries = transcript.fetch()
    except Exception as exc:
        raise TranscriptUnavailable(f"no usable captions for {video_id}: {exc}") from exc

    source = f"youtube_captions_{kind}"
    segments: list[TranscriptSegment] = []
    for entry in entries:
        # 1.x yields FetchedTranscriptSnippet objects, 0.6.x yields dicts.
        text = getattr(entry, "text", None)
        if text is None:
            text = entry["text"]
            start = float(entry["start"])
            duration = float(entry.get("duration", 0.0))
        else:
            start = float(entry.start)
            duration = float(entry.duration or 0.0)

        text = _clean_caption_text(text)
        if not text:
            continue
        segments.append(
            TranscriptSegment(
                text=text,
                start=start,
                end=start + duration,
                source=source,
                confidence=0.9 if kind == "manual" else 0.7,
            )
        )

    if not segments:
        raise TranscriptUnavailable(f"captions for {video_id} were empty")

    segments = _repair_overlaps(segments)
    log.info("fetched %d %s caption segments for %s", len(segments), kind, video_id)
    return segments


def _clean_caption_text(text: str) -> str:
    """Strip caption artefacts: [Music], >> speaker marks, line breaks."""
    text = re.sub(r"\[[^\]]{0,40}\]", " ", text)   # [Music], [Applause], [INAUDIBLE]
    text = re.sub(r"^\s*>>+\s*", " ", text)
    text = text.replace("\n", " ")
    return re.sub(r"\s+", " ", text).strip()


def _repair_overlaps(segments: list[TranscriptSegment]) -> list[TranscriptSegment]:
    """Make segment times non-overlapping and strictly increasing.

    Auto-generated captions routinely overlap - YouTube shows two rolling lines
    at once - and a zero or negative duration would break the proportional word
    timing in the cleaning stage.
    """
    segments = sorted(segments, key=lambda s: s.start)
    for i, seg in enumerate(segments):
        if i + 1 < len(segments):
            seg.end = min(seg.end, segments[i + 1].start)
        if seg.end <= seg.start:
            # Fall back to a reading-speed estimate: ~2.5 words/second.
            seg.end = seg.start + max(0.4, len(seg.text.split()) / 2.5)
    return segments


def download_audio(url: str, out_dir: Path, sample_rate: int = 16000) -> Path:
    """Download the audio track as a mono WAV at `sample_rate`.

    16 kHz mono is what Whisper wants, so converting here avoids a second
    resampling pass later. Re-uses an existing file for the same video id.
    """
    try:
        import yt_dlp
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise RuntimeError("yt-dlp is not installed") from exc

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    video_id = extract_video_id(url)
    target = out_dir / f"{video_id}.wav"
    if target.exists():
        log.info("reusing downloaded audio %s", target)
        return target

    options = {
        "format": "bestaudio/best",
        "outtmpl": str(out_dir / f"{video_id}.%(ext)s"),
        "quiet": True,
        "no_warnings": True,
        "postprocessors": [
            {"key": "FFmpegExtractAudio", "preferredcodec": "wav"},
        ],
        "postprocessor_args": ["-ac", "1", "-ar", str(sample_rate)],
        # Point yt-dlp at our ffmpeg, which may be the bundled one rather than
        # a system install.
        "ffmpeg_location": ffmpeg_directory(),
    }
    log.info("downloading audio for %s", video_id)
    with yt_dlp.YoutubeDL(options) as ydl:
        ydl.download([url])

    if not target.exists():
        # yt-dlp may have written another extension if ffmpeg is missing.
        candidates = sorted(out_dir.glob(f"{video_id}.*"))
        if not candidates:
            raise RuntimeError(f"audio download produced nothing for {video_id}")
        raise RuntimeError(
            f"expected {target.name} but got {candidates[0].name}; "
            "ffmpeg is probably not installed or not on PATH"
        )
    return target


def download_video(
    url: str,
    out_dir: Path,
    max_height: int = 720,
    cookies_from_browser: str | None = None,
) -> Path:
    """Download the video itself - needed by the Phase 2 keyframe branch.

    Capped at 720p: board text is legible at that height and it keeps the
    download and the per-frame SSIM work manageable.
    """
    try:
        import yt_dlp
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise RuntimeError("yt-dlp is not installed") from exc

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    video_id = extract_video_id(url)
    existing = [p for p in out_dir.glob(f"{video_id}.*") if p.suffix != ".wav"]
    if existing:
        log.info("reusing downloaded video %s", existing[0])
        return existing[0]

    options = {
        "format": f"bestvideo[height<={max_height}]+bestaudio/best[height<={max_height}]",
        "outtmpl": str(out_dir / f"{video_id}.%(ext)s"),
        "merge_output_format": "mp4",
        "ffmpeg_location": ffmpeg_directory(),
        "quiet": True,
        "no_warnings": True,
    }
    options.update(_browser_cookie_options(cookies_from_browser))
    log.info("downloading video for %s (<=%dp)", video_id, max_height)
    with yt_dlp.YoutubeDL(options) as ydl:
        ydl.download([url])

    produced = [p for p in out_dir.glob(f"{video_id}.*") if p.suffix != ".wav"]
    if not produced:
        raise RuntimeError(f"video download produced nothing for {video_id}")
    return produced[0]
