"""Phase 2 stages: keyframes -> board_preprocess.

Both stages need the video file itself, which the audio branch does not. For a
YouTube source that means downloading it, so the video path is resolved here
rather than at ingest: a captions-only run never pays for a download.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from lecturelens.ingestion import youtube
from lecturelens.vision.board_preprocess import preprocess_from_config
from lecturelens.vision.keyframes import (
    Keyframe,
    extract_from_config,
    median_frame,
    open_video,
)

log = logging.getLogger(__name__)


class VideoUnavailable(RuntimeError):
    """The board branch needs a video and there is none."""


def resolve_video(ctx) -> Path:
    """The local video file for this source, downloading it if necessary."""
    ingest = ctx.results.get("ingest") or {}
    if ingest.get("video_path"):
        return Path(ingest["video_path"])

    if ingest.get("kind") == "audio":
        raise VideoUnavailable(
            "the source is audio only, so there is no board to read"
        )

    if youtube.is_youtube_url(ctx.source):
        raw_dir = ctx.config.resolve_path("paths.raw")
        video_id = youtube.extract_video_id(ctx.source)
        existing = [
            p for p in raw_dir.glob(f"{video_id}.*")
            if p.suffix.lower() not in (".wav", ".json")
        ]
        if existing:
            log.info("using already-downloaded video %s", existing[0].name)
            return existing[0]
        return youtube.download_video(
            ctx.source,
            raw_dir,
            max_height=ctx.config.get("keyframes.max_height", 720),
            cookies_from_browser=ctx.config.get(
                "ingestion.cookies_from_browser", None
            ),
        )

    path = Path(ctx.source)
    if path.exists():
        return path
    raise VideoUnavailable(f"no video available for {ctx.source}")


def stage_keyframes(ctx) -> dict:
    """Sample the video and keep one image per board state."""
    if ctx.cache.has("keyframes"):
        log.info("keyframes: using cached result")
        return ctx.cache.load("keyframes")

    video_path = resolve_video(ctx)
    out_dir = ctx.cache.artifact_dir("keyframes")
    keyframes, stats = extract_from_config(video_path, out_dir, ctx.config)

    result = {
        "video_path": str(video_path),
        "keyframes": [k.to_dict() for k in keyframes],
        "stats": stats,
    }
    ctx.cache.save("keyframes", result)
    return result


def stage_board_preprocess(ctx) -> dict:
    """Clean each keyframe up for OCR.

    Neighbouring frames around each keyframe are read so the lecturer can be
    replaced with whatever the board looked like when they were not standing
    there. They are sampled from within the same board state - far enough apart
    that the lecturer has moved, close enough that the writing has not changed.
    """
    if ctx.cache.has("board_preprocess"):
        log.info("board_preprocess: using cached result")
        return ctx.cache.load("board_preprocess")

    import cv2

    data = ctx.results.get("keyframes") or stage_keyframes(ctx)
    keyframes = [Keyframe.from_dict(k) for k in data["keyframes"]]
    if not keyframes:
        log.warning("no keyframes to preprocess")
        return {"boards": [], "stats": {"boards": 0}}

    out_dir = ctx.cache.artifact_dir("boards")

    # Live capture has no video file - the saved PNGs are all there is, because
    # the frames in between were never kept. That costs the lecturer removal,
    # which works by replacing the lecturer's pixels with the same board seen
    # at a nearby moment. For a shared screen there is usually no lecturer
    # standing in front of the board at all, so the single-frame path (crop,
    # CLAHE, auto-invert) is the right fallback rather than a compromise.
    video_path = data.get("video_path")
    capture = None
    fps = 0.0
    if video_path:
        capture, fps, _, duration = open_video(video_path)
    else:
        log.info("board_preprocess: no video (live capture); "
                 "single-frame path, no lecturer removal")
    neighbour_span = ctx.config.get("board_preprocess.neighbour_span", 4.0)
    neighbour_count = ctx.config.get("board_preprocess.neighbour_count_wide", 8)

    # Each board state runs from the previous keyframe to this one, since a
    # keyframe marks the end of the state it captures.
    state_starts = {}
    previous_end = 0.0
    for keyframe in keyframes:
        state_starts[keyframe.index] = previous_end
        previous_end = keyframe.timestamp

    boards: list[dict] = []
    try:
        for keyframe in keyframes:
            frame = cv2.imread(keyframe.path)
            if frame is None:
                log.warning("could not read keyframe %s", keyframe.path)
                continue

            # Neighbours must come from the SAME board state. A keyframe sits
            # just before a wipe, so sampling forward in time would cross into
            # the next board - which previously erased the newest writing and
            # left ghosts of the following state. The state runs from the
            # previous keyframe up to this one, so we only look backwards.
            state_start = state_starts[keyframe.index]
            neighbours = []
            if capture is not None and keyframe.timestamp - state_start > 1.0:
                offsets = np.linspace(
                    state_start + 0.5, keyframe.timestamp, neighbour_count + 1
                )[:-1]
                for timestamp in offsets:
                    other = median_frame(capture, fps, float(timestamp), 0.0, 1)
                    if other is not None and other.shape == frame.shape:
                        neighbours.append(other)

            # Only the lecturer's own pixels are replaced, from these
            # same-state frames. Everything already visible is left untouched,
            # so writing added late in the state survives intact.
            processed, meta = preprocess_from_config(frame, neighbours, ctx.config)
            meta["state_start"] = round(state_start, 2)
            meta["neighbours_in_state"] = len(neighbours)
            path = out_dir / f"board_{keyframe.index:03d}.png"
            cv2.imwrite(str(path), processed)
            boards.append(
                {
                    "index": keyframe.index,
                    "timestamp": keyframe.timestamp,
                    "path": str(path),
                    "source_keyframe": keyframe.path,
                    "neighbours_used": len(neighbours),
                    **meta,
                }
            )
    finally:
        if capture is not None:
            capture.release()

    stats = {
        "boards": len(boards),
        "cropped": sum(1 for b in boards if b.get("cropped")),
        "person_removed": sum(1 for b in boards if b.get("person_removed")),
        "inverted": sum(1 for b in boards if b.get("inverted")),
    }
    log.info(
        "preprocessed %d boards (%d cropped, %d de-personed, %d inverted)",
        stats["boards"], stats["cropped"], stats["person_removed"], stats["inverted"],
    )
    result = {"boards": boards, "stats": stats}
    ctx.cache.save("board_preprocess", result)
    return result
