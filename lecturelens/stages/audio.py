"""Phase 1 stages: ingest -> transcribe -> clean -> segment.

Each stage reads its input from the context, checks the cache, and writes its
result back under data/cache/<video_id>/<stage>.json. Stages are deliberately
thin: the work lives in ingestion/, experts/ and nlp/ so each piece can be
tested and evaluated on its own.
"""

from __future__ import annotations

import logging
from pathlib import Path

from lecturelens import gpu
from lecturelens.experts.speech import CaptionExpert, SpeechExpert
from lecturelens.ingestion import upload, youtube
from lecturelens.ingestion.youtube import TranscriptUnavailable
from lecturelens.nlp.cleaning import clean_transcript
from lecturelens.nlp.domain_vocab import build_prompt
from lecturelens.nlp.segmentation import segment as run_segmentation
from lecturelens.schema import Section, Sentence, TranscriptSegment, dump

log = logging.getLogger(__name__)


def _cached_metadata(ctx, source: str) -> dict:
    """Fetch video metadata, keeping any we already have if the fetch fails.

    Metadata is cached as its own stage rather than inside the ingest result,
    because it is expensive to lose: creator chapters are our segmentation
    ground truth, and YouTube rate-limits repeated requests from one address
    ("Sign in to confirm you're not a bot"). Clearing the ingest cache must not
    throw away a reference we already obtained.
    """
    existing = ctx.cache.load("metadata") if ctx.cache.has("metadata") else {}
    if existing.get("chapters") or existing.get("title"):
        log.info("metadata: using cached result (%d chapters)",
                 len(existing.get("chapters") or []))
        return existing

    fetched = youtube.fetch_metadata(
        source,
        cookies_from_browser=ctx.config.get("ingestion.cookies_from_browser", None),
    )
    if not fetched and existing:
        log.warning("metadata fetch failed; keeping the cached copy")
        return existing
    if fetched:
        ctx.cache.save("metadata", fetched)
    else:
        log.warning(
            "no metadata available: Whisper will run without a domain prompt "
            "and segmentation has no reference chapters to be scored against. "
            "If YouTube is blocking requests, set ingestion.cookies_from_browser."
        )
    return fetched


def stage_ingest(ctx) -> dict:
    """Work out what the source is and get a transcript or an audio file.

    Returns a dict with whichever of `segments` / `audio_path` / `video_path`
    applies, so the transcribe stage knows whether it has anything to do.
    """
    if ctx.cache.has("ingest"):
        log.info("ingest: using cached result")
        return ctx.cache.load("ingest")

    source = ctx.source
    raw_dir = ctx.config.resolve_path("paths.raw")
    result: dict = {"source": source}

    if youtube.is_youtube_url(source):
        result["kind"] = "youtube"
        result["video_id"] = youtube.extract_video_id(source)
        if ctx.config.get("ingestion.fetch_metadata", True):
            metadata = _cached_metadata(ctx, source)
            result["metadata"] = metadata
            # Creator chapters, when the video has them, are human ground truth
            # for the segmentation stage - kept for evaluation/eval_segmentation.
            if metadata.get("chapters"):
                result["reference_chapters"] = metadata["chapters"]
        if ctx.config.get("ingestion.prefer_youtube_transcript", True):
            try:
                segments = youtube.fetch_captions(source)
                result["segments"] = dump(segments)
                result["route"] = segments[0].source
            except TranscriptUnavailable as exc:
                log.warning("no captions (%s); falling back to Whisper", exc)
        if "segments" not in result:
            result["audio_path"] = str(
                youtube.download_audio(
                    source,
                    raw_dir,
                    sample_rate=ctx.config.get("ingestion.audio_sample_rate", 16000),
                )
            )
            result["route"] = "whisper"
    else:
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"input not found: {source}")
        kind = upload.classify(path)
        result["kind"] = kind
        if kind == "transcript":
            segments = upload.parse_transcript_file(path)
            result["segments"] = dump(segments)
            result["route"] = segments[0].source
        elif kind == "audio":
            result["audio_path"] = str(path)
            result["route"] = "whisper"
        else:
            result["video_path"] = str(path)
            result["audio_path"] = str(
                upload.extract_audio(
                    path,
                    raw_dir,
                    sample_rate=ctx.config.get("ingestion.audio_sample_rate", 16000),
                )
            )
            result["route"] = "whisper"

    log.info("ingest: kind=%s route=%s", result["kind"], result["route"])
    ctx.cache.save("ingest", result)
    return result


def stage_transcribe(ctx) -> dict:
    """Produce timed transcript segments, running Whisper only if needed."""
    if ctx.cache.has("transcribe"):
        log.info("transcribe: using cached result")
        return ctx.cache.load("transcribe")

    ingest = ctx.results.get("ingest") or stage_ingest(ctx)

    if ingest.get("segments"):
        # Captions or an uploaded transcript: no ASR needed, but wrap it in the
        # same ExpertOutput shape so later stages see one interface.
        segments = [TranscriptSegment.from_dict(s) for s in ingest["segments"]]
        output = CaptionExpert().process(segments)
    else:
        audio_path = ingest.get("audio_path")
        if not audio_path:
            raise RuntimeError("nothing to transcribe: no segments and no audio")

        # Condition decoding on the lecture's own subject vocabulary. Without
        # it, a general ASR model mishears domain terms it has no reason to
        # expect ("Ray Optics" -> "Reoptics", "JEE NEET" -> "J, Neat").
        prompt = None
        if ctx.config.get("speech.use_domain_prompt", True):
            prompt = build_prompt(
                ingest.get("metadata") or {},
                extra_terms=ctx.config.get("speech.extra_terms", None),
            ) or None

        expert = SpeechExpert.from_config(
            ctx.config, device=ctx.device, initial_prompt=prompt
        )
        try:
            output = expert.process(audio_path)
        finally:
            # Whisper's work ends when this stage does, but nothing dropped
            # it - so roughly a gigabyte of a four-gigabyte card stayed
            # occupied right through the board branch, and the OCR experts
            # loading afterwards were short by that much. One of the
            # contributors to the stall this change is part of fixing.
            gpu.release(expert)
            gpu.log_memory("after transcribe")

    result = output.to_dict()
    log.info(
        "transcribe: %d segments, confidence %.2f, source %s",
        len(result["meta"]["segments"]), result["confidence"],
        result["meta"].get("model"),
    )
    ctx.cache.save("transcribe", result)
    return result


def stage_clean(ctx) -> dict:
    """Fillers out, punctuation in, split into timed sentences."""
    if ctx.cache.has("clean"):
        log.info("clean: using cached result")
        return ctx.cache.load("clean")

    transcribed = ctx.results.get("transcribe") or stage_transcribe(ctx)
    segments = [
        TranscriptSegment.from_dict(s) for s in transcribed["meta"]["segments"]
    ]

    sentences, stats = clean_transcript(segments, ctx.config, device=ctx.device)
    result = {"sentences": dump(sentences), "stats": stats}
    log.info(
        "clean: %d sentences, %d fillers removed, punctuation=%s",
        stats["sentences"], stats.get("fillers_removed", 0),
        stats.get("punctuation_restored"),
    )
    ctx.cache.save("clean", result)
    return result


def stage_segment(ctx) -> dict:
    """Group sentences into topic sections with start/end times."""
    if ctx.cache.has("segment"):
        log.info("segment: using cached result")
        return ctx.cache.load("segment")

    cleaned = ctx.results.get("clean") or stage_clean(ctx)
    sentences = [Sentence.from_dict(s) for s in cleaned["sentences"]]

    sections, stats = run_segmentation(sentences, ctx.config, device=ctx.device)
    result = {"sections": dump(sections), "stats": stats}
    ctx.cache.save("segment", result)
    return result


def load_sections(ctx) -> list[Section]:
    """Convenience for later phases: the segmented sections as objects."""
    data = ctx.results.get("segment") or stage_segment(ctx)
    return [Section.from_dict(s) for s in data["sections"]]
