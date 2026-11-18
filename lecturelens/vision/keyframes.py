"""Finding the frames that hold the board's content.

A lecture video is mostly redundant: for thirty seconds nothing changes but the
lecturer's arm, then the board is wiped and refilled. We want one image per
*board state*, taken at the moment that state is most complete.

The method:

    sample every `frame_interval` seconds
      -> suppress the moving lecturer with a short temporal median
      -> score consecutive samples by 1 - SSIM
      -> where the score exceeds the threshold, the board changed
      -> save the sample *before* the change, which holds the most content

Two details matter more than they look:

**Save the frame before, not after.** A lecturer writes progressively and then
erases. The instant before a big change is when the board is fullest; the
instant after is a clean board. Saving the wrong side of the boundary gives
blank images.

**Suppress the lecturer before comparing.** A person walking across the board
changes pixels as much as writing does, so raw SSIM fires constantly on
gesturing. Taking a pixel-wise median of a few frames spread over a second or
two keeps whatever is static (the board) and discards whatever moves (the
lecturer), so the score reflects board content rather than motion.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

from lecturelens.vision.video_type import classify as classify_video
from lecturelens.vision.video_type import settings_for

log = logging.getLogger(__name__)

# SSIM is computed on a small grayscale image: board changes are large-scale
# events, and comparing at full resolution is slower without being better.
SSIM_WIDTH = 480


@dataclass
class Keyframe:
    """One saved board state."""

    index: int
    timestamp: float          # seconds into the video
    path: str
    change_score: float       # 1 - SSIM against the previous sample
    reason: str               # "board_change" | "final_state"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Keyframe":
        return cls(**data)


def open_video(video_path: str | Path):
    """Open a video and return (capture, fps, frame_count, duration)."""
    import cv2

    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"video not found: {path}")

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"OpenCV could not open {path}")

    fps = capture.get(cv2.CAP_PROP_FPS) or 0.0
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if fps <= 0:
        # Some containers report no FPS; 25 is a safe assumption and only
        # affects how we seek, not the timestamps we record.
        log.warning("%s reports no FPS; assuming 25", path.name)
        fps = 25.0
    duration = frame_count / fps if frame_count else 0.0
    return capture, fps, frame_count, duration


def _read_at(capture, frame_index: int):
    """Read one frame by index, or None past the end."""
    import cv2

    capture.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame_index))
    ok, frame = capture.read()
    return frame if ok else None


def median_frame(capture, fps: float, timestamp: float, span: float, count: int):
    """A pixel-wise median of `count` frames spread over `span` seconds.

    This is what removes the moving lecturer: a pixel showing board most of the
    time takes the board's value, while a pixel the lecturer passes through
    briefly is outvoted. With count=1 it degenerates to a single frame, which is
    the right behaviour for slide decks where nobody is in shot.
    """
    if count <= 1:
        return _read_at(capture, int(round(timestamp * fps)))

    offsets = np.linspace(-span / 2, span / 2, count)
    frames = []
    for offset in offsets:
        frame = _read_at(capture, int(round((timestamp + offset) * fps)))
        if frame is not None:
            frames.append(frame)
    if not frames:
        return None
    if len(frames) == 1:
        return frames[0]
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


def _prepare_for_ssim(frame, roi: tuple[float, float, float, float] | None = None):
    """Grayscale, optionally cropped to a region, downscaled for comparison."""
    import cv2

    if roi is not None:
        height, width = frame.shape[:2]
        x0, y0, x1, y1 = roi
        frame = frame[
            int(y0 * height) : int(y1 * height), int(x0 * width) : int(x1 * width)
        ]
        if frame.size == 0:
            raise ValueError(f"roi {roi} selects an empty region")

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape[:2]
    if width > SSIM_WIDTH:
        scale = SSIM_WIDTH / width
        gray = cv2.resize(
            gray, (SSIM_WIDTH, max(1, int(height * scale))), interpolation=cv2.INTER_AREA
        )
    return gray


def _crop_roi_gray(gray, roi: tuple[float, float, float, float] | None):
    """Apply a fractional ROI to an already-greyscale, already-scaled frame."""
    if roi is None:
        return gray
    height, width = gray.shape[:2]
    x0, y0, x1, y1 = roi
    cropped = gray[
        int(y0 * height) : int(y1 * height), int(x0 * width) : int(x1 * width)
    ]
    if cropped.size == 0:
        raise ValueError(f"roi {roi} selects an empty region")
    return cropped


def change_score(previous, current) -> float:
    """1 - SSIM between two prepared frames. 0 = identical, 1 = unrelated."""
    from skimage.metrics import structural_similarity

    if previous is None or current is None:
        return 1.0
    if previous.shape != current.shape:
        return 1.0

    # SSIM needs the window to fit inside the image.
    smallest = min(previous.shape[:2])
    window = min(7, smallest if smallest % 2 else smallest - 1)
    if window < 3:
        return float(np.mean(np.abs(previous.astype(float) - current.astype(float))) / 255)

    similarity = structural_similarity(previous, current, win_size=window)
    return float(1.0 - similarity)


def sample_with_ffmpeg(
    video_path: str | Path,
    interval: float,
    median_count: int,
    out_dir: Path,
    width: int = SSIM_WIDTH,
) -> list[tuple[float, np.ndarray]] | None:
    """Decode the sampled frames in one sequential ffmpeg pass.

    Seeking per sample is catastrophically slow: measured on the reference
    lecture (720p H.264, 25 fps), a random seek costs ~1058 ms against ~9 ms for
    a sequential frame, because every seek re-decodes from the preceding
    keyframe. Scoring a 15-minute video by seeking took 24 minutes; an hour-long
    lecture would take an hour and a half.

    ffmpeg decodes the file once, in order, and emits only the frames we asked
    for - already downscaled and greyscaled, which is all SSIM needs. Returns
    None if ffmpeg is unavailable so the caller can fall back to seeking.
    """
    import subprocess

    import cv2

    from lecturelens.media import FFmpegMissing, ffmpeg_path

    try:
        binary = ffmpeg_path()
    except FFmpegMissing:
        log.warning("ffmpeg unavailable; falling back to seek-based sampling")
        return None

    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob("sample_*.png"):
        stale.unlink()

    # `median_count` frames per sample interval, so consecutive groups can be
    # medianed to suppress the moving lecturer.
    rate = max(1, median_count) / interval
    command = [
        binary, "-y", "-loglevel", "error",
        "-i", str(video_path),
        "-vf", f"fps={rate},scale={width}:-1,format=gray",
        "-fps_mode", "passthrough",
        str(out_dir / "sample_%06d.png"),
    ]
    try:
        subprocess.run(command, check=True, capture_output=True)
    except subprocess.CalledProcessError as exc:
        log.warning(
            "ffmpeg sampling failed (%s); falling back to seek-based sampling",
            exc.stderr.decode(errors="replace")[:200],
        )
        return None

    files = sorted(out_dir.glob("sample_*.png"))
    if not files:
        return None

    samples: list[tuple[float, np.ndarray]] = []
    step = max(1, median_count)
    # The group must be CENTRED on its sample time. Running it forward from the
    # sample instead makes a group that straddles a board wipe mix the two
    # states, which splits one sharp change across two samples and pushes both
    # under the threshold - measured as 2 of 3 changes found instead of 3 of 3.
    shift = (step - 1) // 2
    sample_count = len(files) // step
    for k in range(sample_count):
        start = max(0, k * step - shift)
        group = [
            cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
            for f in files[start : start + step]
        ]
        group = [g for g in group if g is not None]
        if not group:
            continue
        frame = (
            group[0] if len(group) == 1
            else np.median(np.stack(group), axis=0).astype(np.uint8)
        )
        samples.append((k * interval, frame))

    log.info(
        "sampled %d points from %d decoded frames in one ffmpeg pass",
        len(samples), len(files),
    )
    return samples


def adaptive_threshold(
    scores: list[float], sigma: float = 2.0, floor: float = 0.02
) -> float:
    """Pick a change threshold from the video's own score distribution.

    A fixed threshold does not transport between videos. The absolute size of an
    SSIM drop depends on how much of the frame the board fills, the camera, the
    lighting and how much gets written - measured on a synthetic lecture, a real
    board wipe scored 0.07 while the config's nominal 0.85 similarity demanded
    0.15, so nothing was ever detected.

    What *does* transport is that a board change is an outlier against that
    video's own background of small scores. So the threshold is `mean + sigma *
    std` over all sampled scores, with `floor` guarding the degenerate case of
    an almost perfectly static video where std is near zero.
    """
    if not scores:
        return floor
    array = np.asarray(scores, dtype=np.float64)
    return max(floor, float(array.mean() + sigma * array.std()))


def _local_maxima(scores: list[float], threshold: float) -> list[int]:
    """Indices of scores that are above `threshold` and peak locally.

    Peak-finding matters because one board wipe spans two samples: the score
    rises and falls around it. Without this, a single change produces a cluster
    of detections.
    """
    peaks: list[int] = []
    for i, score in enumerate(scores):
        if score < threshold:
            continue
        if i > 0 and scores[i - 1] > score:
            continue
        if i < len(scores) - 1 and scores[i + 1] > score:
            continue
        peaks.append(i)
    return peaks


def _fill_long_gaps(
    moments: list[tuple[float, float]],
    timestamps: list[float],
    scores: list[float],
    max_gap_seconds: float,
    frame_interval: float,
) -> list[tuple[float, float, str]]:
    """Guarantee the board is observed at least every `max_gap_seconds`.

    Change detection alone leaves the board unobserved for minutes at a time:
    measured across the three reference lectures the largest gaps were 174s,
    250s and 300s, and on a continuously drawn board like Khan Academy's - ink
    accumulating smoothly, never wiped - only four states were detected in
    eleven minutes.

    That is a real loss, not a cosmetic one. Everything downstream is anchored
    to a board being on screen: twelve of fourteen deictic mentions in that
    lecture had *no candidate region at all*, and the three worst reference
    failures on the slide lecture all fall inside its two longest gaps. A
    lecturer who talks for three minutes without triggering an SSIM outlier is
    still writing, and the notes need to see it.

    So where a gap exceeds the limit, extra frames are taken inside it at the
    locally strongest change - the best evidence available of the board having
    moved - falling back to the midpoint when the stretch is genuinely static.
    These are marked `gap_fill` so they can be told from detected changes.
    """
    if max_gap_seconds <= 0 or not timestamps:
        return [(m, s, "board_change") for m, s in moments]

    filled: list[tuple[float, float, str]] = [
        (m, s, "board_change") for m, s in moments
    ]
    # Include the ends so an unobserved opening or closing stretch is covered.
    bounds = [0.0] + [m for m, _ in moments] + [timestamps[-1]]

    for start, end in zip(bounds, bounds[1:]):
        span = end - start
        if span <= max_gap_seconds:
            continue
        # Budget for the snap: a filled moment lands on the nearest sampled
        # instant, which can sit up to one frame interval from its target, so
        # dividing by the raw limit lets the realised gap exceed it.
        budget = max(frame_interval, max_gap_seconds - frame_interval)
        needed = math.ceil(span / budget) - 1
        for step in range(1, needed + 1):
            target = start + step * span / (needed + 1)
            # Snap to the nearest sampled instant and no further. Snapping to
            # the strongest change in a wide window was the first attempt and
            # it defeated the purpose: moving frames towards whatever movement
            # there was bunched them together and left a 90s hole behind, so
            # the guarantee this function exists to make no longer held.
            if timestamps:
                nearest = min(
                    range(len(timestamps)),
                    key=lambda i: abs(timestamps[i] - target),
                )
                moment = timestamps[nearest] - frame_interval
                score = scores[nearest] if nearest < len(scores) else 0.0
            else:
                moment, score = target, 0.0
            filled.append((max(0.0, moment), score, "gap_fill"))

    filled.sort(key=lambda row: row[0])
    return filled


def extract_keyframes(
    video_path: str | Path,
    out_dir: str | Path,
    frame_interval: float = 2.0,
    ssim_threshold: float | None = None,
    min_gap_seconds: float = 10.0,
    max_gap_seconds: float = 60.0,
    max_keyframes: int = 200,
    median_count: int = 3,
    median_span: float = 1.0,
    roi: tuple[float, float, float, float] | None = None,
    save_frame_before_change: bool = True,
    adaptive: bool = True,
    adaptive_sigma: float = 2.0,
) -> tuple[list[Keyframe], dict]:
    """Extract one image per board state. Returns the keyframes and stats.

    Two passes. The first scores every sample against the one before it; the
    second decides which of those scores are board changes and writes out the
    corresponding frames. Scoring first is what allows the threshold to be set
    from the distribution of scores in *this* video rather than from a constant,
    and it costs nothing extra: only the small comparison images are held, and
    the handful of frames actually saved are re-read by seeking.

    Set `adaptive=False` with an explicit `ssim_threshold` to use a fixed
    similarity cutoff instead, as a baseline to compare against.
    """
    import cv2

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    capture, fps, frame_count, duration = open_video(video_path)

    log.info(
        "%s: %.1f fps, %d frames, %.0fs; sampling every %.1fs",
        Path(video_path).name, fps, frame_count, duration, frame_interval,
    )

    # ---- pass 1: score every sample -------------------------------------
    timestamps: list[float] = []
    scores: list[float] = []
    try:
        samples = sample_with_ffmpeg(
            video_path, frame_interval, median_count,
            out_dir=Path(out_dir) / "_samples",
        )

        if samples is not None:
            previous = None
            for timestamp, gray in samples:
                prepared = _crop_roi_gray(gray, roi)
                if previous is not None:
                    timestamps.append(timestamp)
                    scores.append(change_score(previous, prepared))
                previous = prepared
        else:
            # Fallback: seek per sample. Correct but far slower - see
            # sample_with_ffmpeg for the measured difference.
            previous = None
            timestamp = 0.0
            while duration == 0.0 or timestamp <= duration:
                frame = median_frame(capture, fps, timestamp, median_span, median_count)
                if frame is None:
                    break
                prepared = _prepare_for_ssim(frame, roi)
                if previous is not None:
                    timestamps.append(timestamp)
                    scores.append(change_score(previous, prepared))
                previous = prepared
                timestamp += frame_interval

        if not scores:
            log.warning("%s yielded no comparable frames", Path(video_path).name)
            return [], {"video": str(video_path), "samples": 0, "keyframes": 0}

        # ---- pass 2: choose changes and write frames --------------------
        if adaptive:
            threshold = adaptive_threshold(scores, sigma=adaptive_sigma)
            mode = f"adaptive(sigma={adaptive_sigma})"
        else:
            threshold = 1.0 - (ssim_threshold if ssim_threshold is not None else 0.85)
            mode = f"fixed(ssim={ssim_threshold})"

        # What kind of video this is, judged from its own change scores. This
        # was meant to adapt the gaps per type; measurement showed that every
        # board dropped costs content a student needs, so `SETTINGS` overrides
        # nothing and this is a label recorded with the keyframes. The call is
        # kept rather than inlined because the override path is the thing a
        # future measurement would re-open, and it should re-open here.
        video_type = classify_video(scores, duration, threshold)
        overrides = settings_for(video_type)
        min_gap_seconds = overrides.get("min_gap_seconds", min_gap_seconds)
        max_gap_seconds = overrides.get("max_gap_seconds", max_gap_seconds)

        peaks = _local_maxima(scores, threshold)
        # Strongest first, so that when two changes fall inside one min_gap the
        # better-evidenced one is the one kept.
        ordered = sorted(peaks, key=lambda i: -scores[i])

        chosen: list[int] = []
        for peak in ordered:
            # The change happened between the previous sample and this one, so
            # the previous sample is the fullest view of the state that ended.
            moment = (
                timestamps[peak] - frame_interval
                if save_frame_before_change
                else timestamps[peak]
            )
            if any(
                abs(moment - (timestamps[c] - frame_interval if save_frame_before_change
                              else timestamps[c])) < min_gap_seconds
                for c in chosen
            ):
                continue
            chosen.append(peak)
            if len(chosen) >= max_keyframes:
                log.warning("hit max_keyframes=%d", max_keyframes)
                break

        keyframes: list[Keyframe] = []

        def save(moment: float, score: float, reason: str) -> None:
            frame = median_frame(capture, fps, moment, median_span, median_count)
            if frame is None:
                frame = _read_at(capture, int(round(moment * fps)))
            if frame is None:
                log.warning("could not read a frame at %.1fs", moment)
                return
            index = len(keyframes)
            path = out_dir / f"kf_{index:03d}_{int(moment):06d}s.png"
            cv2.imwrite(str(path), frame)
            keyframes.append(
                Keyframe(
                    index=index,
                    timestamp=round(moment, 2),
                    path=str(path),
                    change_score=round(score, 4),
                    reason=reason,
                )
            )

        moments = sorted(
            (
                timestamps[p] - frame_interval if save_frame_before_change
                else timestamps[p],
                scores[p],
            )
            for p in chosen
        )
        moments = _fill_long_gaps(
            moments, timestamps, scores, max_gap_seconds, frame_interval
        )
        for moment, score, reason in moments:
            save(max(0.0, moment), score, reason)

        # The final board state never ends in a change, so the loop never
        # reaches it - yet it is often the most complete board of the lecture.
        final_moment = timestamps[-1]
        if not moments or final_moment - moments[-1][0] >= min_gap_seconds:
            save(final_moment, 0.0, "final_state")
    finally:
        capture.release()

    stats = {
        "video": str(video_path),
        "fps": round(fps, 2),
        "duration": round(duration, 1),
        "samples": len(scores) + 1,
        "peaks_above_threshold": len(peaks),
        "keyframes": len(keyframes),
        "suppressed_by_min_gap": len(peaks) - len(chosen),
        "gap_fill_keyframes": sum(1 for k in keyframes if k.reason == "gap_fill"),
        "mean_change_score": round(float(np.mean(scores)), 4),
        "max_change_score": round(float(np.max(scores)), 4),
        "change_threshold": round(threshold, 4),
        "threshold_mode": mode,
        "median_count": median_count,
        "roi": list(roi) if roi else None,
        # What the picture's behaviour says this lecture is, and the
        # gaps that followed from it. Recorded so a surprising board
        # count can be explained rather than guessed at.
        "video_type": video_type.to_dict(),
        "min_gap_seconds": min_gap_seconds,
        "max_gap_seconds": max_gap_seconds,
    }
    log.info(
        "%d keyframes from %d samples: threshold %.4f (%s), %d peaks, "
        "%d suppressed by min gap",
        len(keyframes), stats["samples"], threshold, mode,
        len(peaks), stats["suppressed_by_min_gap"],
    )
    return keyframes, stats


def extract_from_config(
    video_path: str | Path, out_dir: str | Path, config
) -> tuple[list[Keyframe], dict]:
    roi = config.get("keyframes.roi", None)
    return extract_keyframes(
        video_path,
        out_dir,
        frame_interval=config.get("keyframes.frame_interval", 2.0),
        ssim_threshold=config.get("keyframes.ssim_threshold", 0.85),
        min_gap_seconds=config.get("keyframes.min_gap_seconds", 10.0),
        max_gap_seconds=config.get("keyframes.max_gap_seconds", 60.0),
        max_keyframes=config.get("keyframes.max_keyframes", 200),
        median_count=config.get("keyframes.median_count", 3),
        median_span=config.get("keyframes.median_span", 1.0),
        roi=tuple(roi) if roi else None,
        save_frame_before_change=config.get("keyframes.save_frame_before_change", True),
        adaptive=config.get("keyframes.adaptive_threshold", True),
        adaptive_sigma=config.get("keyframes.adaptive_sigma", 2.0),
    )
