"""Making a board image readable by OCR.

A raw keyframe is a photo of a room, not a document: the board occupies part of
the frame, the lecturer stands in front of it, the lighting is uneven, and a
blackboard is light-on-dark while every OCR model expects dark-on-light.

Four steps, each independently switchable from the config because which ones
help depends on the recording:

    1. crop        find the board and discard the rest of the room
    2. de-person   remove the lecturer, filling the hole from other frames
    3. contrast    CLAHE, which equalises locally and so survives a projector
                   hot-spot or a window on one side
    4. polarity    invert a dark board so text is dark on light

The de-person step is the interesting one. A segmentation mask tells us *which*
pixels are the lecturer, but not what is behind them. Those pixels are filled
from frames where the lecturer stood elsewhere, which is real information rather
than inpainting's plausible guess - the board behind them was genuinely visible
at some other moment.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

_SEGMENTER = None


# ------------------------------------------------------------------- 1. crop

def detect_board_region(frame, margin: float = 0.02) -> tuple[int, int, int, int]:
    """Find the board as a bounding box (x0, y0, x1, y1).

    Boards are large, roughly rectangular and more uniform than the room around
    them. We threshold for large uniform areas, take the biggest plausible
    contour, and fall back to the whole frame when nothing convincing is found -
    cropping wrongly is far worse than not cropping.
    """
    import cv2

    height, width = frame.shape[:2]
    full = (0, 0, width, height)
    frame_area = width * height

    # The board surface is the largest near-uniform area in shot, so the most
    # common colour in the frame is almost always the board itself. Finding that
    # colour and taking the biggest connected region of it is far more reliable
    # than edge detection, which trips over writing, reflections and the frame
    # border. Colours are quantised first so that lighting gradients across one
    # surface still count as the same colour.
    quantised = (frame // 32).astype(np.int32)
    flat = quantised[:, :, 0] * 64 + quantised[:, :, 1] * 8 + quantised[:, :, 2]
    values, counts = np.unique(flat, return_counts=True)
    modal = values[int(np.argmax(counts))]
    if counts.max() < 0.10 * frame_area:
        return full      # nothing uniform enough to be a board

    mask = (flat == modal).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count < 2:
        return full

    best = None
    for label in range(1, count):
        x, y, w, h, area = stats[label]
        if area < 0.15 * frame_area:      # too small to be the board
            continue
        if w * h > 0.985 * frame_area:    # that is just the whole frame
            continue
        aspect = w / max(1, h)
        if not 0.8 <= aspect <= 6.0:      # boards are wider than tall
            continue
        if best is None or area > best[0]:
            best = (area, (x, y, w, h))

    if best is None:
        return full

    _, (x, y, w, h) = best
    pad_x, pad_y = int(margin * width), int(margin * height)
    return (
        max(0, x - pad_x),
        max(0, y - pad_y),
        min(width, x + w + pad_x),
        min(height, y + h + pad_y),
    )


def crop(frame, box: tuple[int, int, int, int]):
    x0, y0, x1, y1 = box
    return frame[y0:y1, x0:x1]


# -------------------------------------------------------------- 2. de-person

def person_mask_from_background(
    target,
    background,
    diff_threshold: int = 40,
    min_area_fraction: float = 0.012,
    min_fill_ratio: float = 0.30,
    min_aspect: float = 0.8,
):
    """Boolean mask of the lecturer, found by differencing against the board.

    `background` is a temporal median of nearby frames, in which a moving
    lecturer has been outvoted and only the board survives. Whatever differs
    strongly from it is either the lecturer or freshly-written text, and the two
    are told apart by shape:

    - the lecturer is one **large, solid** blob - a high share of its bounding
      box is filled
    - writing is **thin, sparse and wide** - many small components, each
      filling little of its bounding box, and a merged line of text is far
      wider than it is tall where a standing person is not

    So a component is kept only if it is big (`min_area_fraction` of the frame),
    solid (`min_fill_ratio`) and at least as tall as it is wide (`min_aspect`).
    All three are needed: text written late in a state legitimately differs from
    the earlier background, and without the aspect test it gets masked and
    erased. This keeps writing and removes people
    without needing a segmentation model, which matters because MediaPipe 1.2
    dropped the `solutions.selfie_segmentation` API this code first used and its
    replacement needs a separately downloaded model file.
    """
    import cv2

    if background is None or background.shape != target.shape:
        return None

    difference = np.abs(
        target.astype(np.int16) - background.astype(np.int16)
    ).max(axis=2)
    raw = (difference > diff_threshold).astype(np.uint8)

    # Close small holes so a person reads as one blob, then drop specks. The
    # kernel is kept small on purpose: closing aggressively merges a line of
    # characters into one solid bar, which then looks exactly like a person.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, kernel, iterations=1)
    cleaned = cv2.morphologyEx(
        cleaned, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
    )

    count, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    height, width = target.shape[:2]
    frame_area = height * width
    mask = np.zeros((height, width), dtype=bool)

    kept = 0
    for label in range(1, count):
        x, y, w, h, area = stats[label]
        if area < min_area_fraction * frame_area:
            continue
        if area / max(1, w * h) < min_fill_ratio:
            continue   # thin and sparse: writing, not a person
        if h / max(1, w) < min_aspect:
            # A standing lecturer is at least as tall as they are wide; a line
            # of writing is many times wider than tall. Without this test,
            # text written late in a board state - which legitimately differs
            # from the earlier background - gets masked and erased.
            continue
        mask |= labels == label
        kept += 1

    if not kept:
        return None
    coverage = float(mask.mean())
    if coverage > 0.6:
        # Something went wrong - that much of the frame cannot be the lecturer,
        # and filling it would blank the board.
        log.debug("person mask covers %.0f%% of frame; ignoring", coverage * 100)
        return None
    return mask


def person_mask(frame, threshold: float = 0.5, model_path: str | None = None):
    """Boolean person mask via MediaPipe's Tasks API, if a model is available.

    Returns None when no model is configured, which is the default: MediaPipe
    1.2 requires a downloaded `.tflite` segmenter, so the background-difference
    method above is the primary path. This is kept as an opt-in alternative for
    the case it handles better - a lecturer standing still, whom a temporal
    median cannot remove.
    """
    global _SEGMENTER

    if not model_path or not Path(model_path).exists():
        return None

    try:
        import cv2
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
    except ImportError:
        log.debug("mediapipe tasks API unavailable; skipping")
        return None

    try:
        if _SEGMENTER is None:
            options = vision.ImageSegmenterOptions(
                base_options=mp_python.BaseOptions(model_asset_path=model_path),
                output_confidence_masks=True,
            )
            _SEGMENTER = vision.ImageSegmenter.create_from_options(options)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = _SEGMENTER.segment(image)
        if not result or not result.confidence_masks:
            return None
        # The confidence mask, not the category mask: for this model the
        # category mask labels the *background* 255, so thresholding it above
        # zero selects the board and would erase everything except the lecturer.
        mask = np.squeeze(result.confidence_masks[0].numpy_view()) > threshold
    except Exception as exc:
        log.debug("mediapipe segmentation failed (%s); skipping", exc)
        return None

    coverage = float(mask.mean())
    if coverage > 0.6 or coverage < 0.005:
        return None
    return mask


def remove_person(
    target,
    others: list,
    dilate: int = 15,
    threshold: float = 0.5,
    model_path: str | None = None,
):
    """Replace the lecturer in `target` with board pixels from `others`.

    The replacement pixels are a median across the other frames - what the board
    looked like whenever the lecturer was not standing there. That is real
    observed content, not an inpainted guess.

    The mask is dilated before filling because mask edges clip hair and
    shoulders, and a leftover halo of lecturer confuses OCR more than a slightly
    oversized patch does.
    """
    import cv2

    usable = [f for f in others if f is not None and f.shape == target.shape]
    if not usable:
        return target, 0.0

    background = np.median(np.stack(usable), axis=0).astype(np.uint8)

    mask = person_mask(target, threshold=threshold, model_path=model_path)
    if mask is None:
        mask = person_mask_from_background(target, background)
    if mask is None:
        return target, 0.0

    if dilate > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate, dilate))
        mask = cv2.dilate(mask.astype(np.uint8), kernel).astype(bool)

    out = target.copy()
    out[mask] = background[mask]

    # When the lecturer never steps away from a spot for the whole board state,
    # the median background still contains them, so the fill above only leaves a
    # ghost. That is worse than nothing for OCR, which will try to read it. The
    # board behind them was genuinely never observed, so rather than inpaint
    # (which would invent board content) we flatten the area to the board's own
    # background colour: an honestly blank region, with the area recorded in
    # `person_fraction` so later phases know something was hidden there.
    # The segmentation model goes first here, not the background difference.
    # After the fill above, `out` matches `background` wherever the mask was, so
    # differencing the two finds nothing inside the filled area and instead
    # latches onto unrelated motion beside it - which flattened a halo around
    # the lecturer while leaving the lecturer himself untouched. Segmentation
    # looks at what the pixels *are*, so it still finds a ghost after filling.
    residual = None
    if model_path:
        residual = person_mask(out, threshold=threshold, model_path=model_path)
    if residual is None:
        residual = person_mask_from_background(out, background)
    if residual is not None and residual.mean() > 0.02:
        if dilate > 0:
            residual = cv2.dilate(
                residual.astype(np.uint8),
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate, dilate)),
            ).astype(bool)
        out[residual] = board_background_colour(out, exclude=residual)
        mask = mask | residual

    # Soften the patch boundary. Filling a region with a flat colour leaves a
    # step edge, and adaptive thresholding reads a step edge as ink: measured on
    # the reference handwriting lecture, the outline of the flattened lecturer
    # survived as a single connected contour running from the derivation down to
    # the marker tray, which then merged every block on that half of the board
    # into one region. The patch is known to carry no content, so blurring its
    # rim costs nothing and removes the artefact at source.
    out = feather_edges(out, mask)

    return out, float(mask.mean())


def feather_edges(frame, mask, radius: int = 15):
    """Blur `frame` in a narrow band around the boundary of `mask`.

    Only the rim is touched - the inside of the patch and the untouched board
    both keep their pixels exactly.
    """
    import cv2

    if mask is None or not mask.any():
        return frame

    sigma = max(1.0, radius / 3.0)
    alpha = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), sigma)
    band = (alpha > 0.02) & (alpha < 0.98)
    if not band.any():
        return frame

    out = frame.copy()
    blurred = cv2.GaussianBlur(frame, (0, 0), sigma)
    out[band] = blurred[band]
    return out


def board_background_colour(frame, exclude=None):
    """The board's own surface colour, as a BGR triple.

    Taken as the median of the frame outside `exclude`, which is dominated by
    board surface rather than writing - writing covers only a small share of a
    board, so the median lands on the surface.
    """
    if exclude is None:
        pixels = frame.reshape(-1, 3)
    else:
        keep = ~exclude
        if not keep.any():
            return np.array([255, 255, 255], dtype=np.uint8)
        pixels = frame[keep]
    return np.median(pixels, axis=0).astype(np.uint8)


# --------------------------------------------------------------- 3. contrast

def apply_clahe(frame, clip_limit: float = 2.0, grid: int = 8):
    """Contrast-limited adaptive histogram equalisation on the luminance only.

    Applied to L in LAB space so colours (chalk, marker, highlighting) are not
    shifted - only brightness is equalised, and locally, so one bright corner
    does not wash out the rest.
    """
    import cv2

    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    lightness, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(grid, grid))
    equalised = clahe.apply(lightness)
    return cv2.cvtColor(cv2.merge([equalised, a, b]), cv2.COLOR_LAB2BGR)


# --------------------------------------------------------------- 4. polarity

def is_dark_board(frame, percentile: float = 60.0, cutoff: int = 110) -> bool:
    """True if this looks like a blackboard (light writing on a dark surface).

    Judged on a high percentile of brightness rather than the mean: writing is
    a small fraction of the pixels, so the mean is dominated by the surface. If
    even the 60th percentile is dark, the surface itself is dark.
    """
    import cv2

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(np.percentile(gray, percentile)) < cutoff


def invert(frame):
    return 255 - frame


# ------------------------------------------------------------------ pipeline

def preprocess_board(
    frame,
    neighbours: list | None = None,
    crop_board: bool = True,
    remove_lecturer: bool = True,
    clahe_clip_limit: float = 2.0,
    clahe_grid: int = 8,
    auto_invert: bool = True,
    target_width: int = 1600,
    person_dilate: int = 15,
    person_model_path: str | None = None,
    crop_margin: float = 0.035,
) -> tuple[np.ndarray, dict]:
    """Run the whole board pipeline on one keyframe.

    `neighbours` are other frames of the same board state, used to fill in
    whatever the lecturer was covering.
    """
    import cv2

    meta: dict = {"original_shape": list(frame.shape[:2])}
    out = frame

    if remove_lecturer:
        out, covered = remove_person(
            out, neighbours or [], dilate=person_dilate, model_path=person_model_path
        )
        meta["person_fraction"] = round(covered, 4)
        meta["person_removed"] = covered > 0

    if crop_board:
        box = detect_board_region(out, margin=crop_margin)
        cropped = crop(out, box)
        # Guard against a crop that threw away most of the image.
        if cropped.size and cropped.shape[0] > 50 and cropped.shape[1] > 50:
            out = cropped
            meta["crop_box"] = list(box)
            meta["cropped"] = box != (0, 0, frame.shape[1], frame.shape[0])
        else:
            meta["cropped"] = False

    if auto_invert and is_dark_board(out):
        out = invert(out)
        meta["inverted"] = True
    else:
        meta["inverted"] = False

    if clahe_clip_limit > 0:
        out = apply_clahe(out, clahe_clip_limit, clahe_grid)
        meta["clahe"] = True

    height, width = out.shape[:2]
    if target_width and width != target_width:
        scale = target_width / width
        # INTER_CUBIC when upscaling keeps thin chalk strokes joined up, which
        # matters a lot to OCR; INTER_AREA is the right choice downscaling.
        interpolation = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
        out = cv2.resize(
            out, (target_width, max(1, int(height * scale))),
            interpolation=interpolation,
        )
    meta["final_shape"] = list(out.shape[:2])
    return out, meta


def preprocess_from_config(frame, neighbours, config) -> tuple[np.ndarray, dict]:
    return preprocess_board(
        frame,
        neighbours=neighbours,
        crop_board=config.get("board_preprocess.crop_board", True),
        remove_lecturer=config.get("board_preprocess.remove_person", True),
        clahe_clip_limit=config.get("board_preprocess.clahe_clip_limit", 2.0),
        clahe_grid=config.get("board_preprocess.clahe_grid", 8),
        auto_invert=config.get("board_preprocess.auto_invert", True),
        target_width=config.get("board_preprocess.target_width", 1600),
        person_dilate=config.get("board_preprocess.person_dilate", 15),
        person_model_path=config.get("board_preprocess.person_model_path", None),
        crop_margin=config.get("board_preprocess.crop_margin", 0.035),
    )
