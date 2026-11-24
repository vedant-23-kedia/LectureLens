"""The picture a reader should see, taken from the video rather than repaired.

The figures in the exported notes were crops of the *preprocessed* board, and
preprocessing exists to serve OCR, not a reader. By the time a crop reached
the page it had been inverted, contrast-stretched by CLAHE, upscaled, and -
the fault the review actually named - had the lecturer flattened to a solid
colour and the rim of that patch blurred by `feather_edges`. On one physics
slide that left a soft grey ghost of a man standing beside the ray diagram.

The instinct is to blur less, or to inpaint better. Both are wrong, and for
the reason already written into `board_preprocess`: the board behind the
lecturer **was** visible, just not in that frame. A lecturer moves. Some other
frame of the same board state shows that region unobstructed, and a real frame
needs no repair at all - it is sharp, correctly coloured, and carries whatever
texture the video carried.

So this module does not edit pixels. It searches:

1. map the region's box back through the crop, scale and resize that
   preprocessing applied, so it addresses the original video frame;
2. decode a handful of frames spanning the board's state;
3. ask the segmenter how much of the box each frame has a person standing in;
4. return the real frame with the least of one.

Nothing published here is a composite: the search picks a frame, it does not
build one. When every frame is occluded the choice is the least bad one,
which is still an honest photograph of the board rather than an invention.

Step 3 is segmentation and not the obvious alternative - comparing each frame
against the per-pixel median - because that alternative was tried and is
wrong for this material. It assumes the lecturer is transient, so the median
is a clean plate. On these lectures the lecturer is in frame continuously:
`person_fraction` never drops below 0.158 on any of the twenty-four physics
boards. The median is then contaminated, and the frame "closest to the
median" is a frame with the lecturer in it. The median comparison is kept
only as a fallback for when no segmentation model is installed, with that
limitation stated at `_median_choice`.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

log = logging.getLogger(__name__)

#: Seconds either side of the board's timestamp to look for a clean view.
#: A board state is held for as long as the lecturer talks over it, so there
#: is usually a wide choice; the span is clamped to the state's own bounds so
#: a frame of the *next* slide is never returned.
SEARCH_SPAN = 8.0

#: How many frames to decode in that span. Nine is enough to find a gap in
#: the lecturer's movement and cheap enough to run for every figure.
SEARCH_FRAMES = 9


#: How much to grow a region box before cropping, as a share of its size.
#: The segmenter's boxes are drawn tight around connected ink, which is
#: right for OCR and wrong for a picture: one published figure cut the
#: equation along the bottom of the slide through the middle of its
#: characters. A small margin costs nothing and keeps a formula whole.
BOX_PADDING = 0.04

#: The margin never falls below this many pixels, because 4% of a small box
#: is not a margin at all.
MIN_PADDING = 12


def region_box_in_source(box, board: dict,
                         padding: float = BOX_PADDING) -> tuple[int, int, int, int]:
    """Where a region's box falls in the original video frame.

    Preprocessing cropped the frame to `crop_box`, then resized that crop to
    `final_shape`, and region boxes are in `final_shape` coordinates. This
    undoes both, in that order, then grows the result by `padding`.
    """
    x0, y0, x1, y1 = (int(float(v)) for v in board["crop_box"])
    final_h, final_w = board["final_shape"]
    scale_x = (x1 - x0) / float(final_w or 1)
    scale_y = (y1 - y0) / float(final_h or 1)
    bx0, by0, bx1, by1 = (float(v) for v in box)

    left = x0 + bx0 * scale_x
    top = y0 + by0 * scale_y
    right = x0 + bx1 * scale_x
    bottom = y0 + by1 * scale_y

    if padding:
        grow_x = max(MIN_PADDING, (right - left) * padding)
        grow_y = max(MIN_PADDING, (bottom - top) * padding)
        left, right = left - grow_x, right + grow_x
        top, bottom = top - grow_y, bottom + grow_y

    return (int(left), int(top), int(right), int(bottom))


def _candidate_times(board: dict, span: float, count: int,
                     duration: float | None) -> list[float]:
    """Timestamps to sample, kept inside this board's own state.

    Both bounds matter, and the upper one matters most. A board state can be
    a few seconds long, and sampling past its end returns a frame of the
    *next* slide - a different diagram, published under this one's caption,
    with nothing in the document to show it had happened. `state_end` is
    supplied by `FigureSource` from the following board; without it the span
    is the only guard, so it is kept deliberately modest.
    """
    centre = float(board.get("timestamp") or 0.0)
    start = float(board.get("state_start", centre) or centre)
    low = max(start, centre - span, 0.0)
    high = centre + span
    end = board.get("state_end")
    if end is not None:
        high = min(high, float(end))
    if duration:
        high = min(high, duration - 0.1)
    if high <= low:
        return [centre]
    step = (high - low) / max(1, count - 1)
    return [low + step * i for i in range(count)]


def _person_coverage(frame, window, model_path: str | None) -> float | None:
    """How much of `window` the segmenter says a person is standing in.

    -> None when no model is installed, which is the signal to fall back.
    """
    if not model_path:
        return None
    from lecturelens.vision.board_preprocess import person_mask

    mask = person_mask(frame, model_path=model_path)
    if mask is None:
        return None
    x0, y0, x1, y1 = window
    patch = mask[y0:y1, x0:x1]
    return float(patch.mean()) if patch.size else 0.0


def _median_choice(crops) -> int:
    """Index of the crop closest to the set's per-pixel median.

    A weak criterion, kept only for installations without a segmentation
    model. It assumes whatever is in the way is in a minority of the frames
    sampled; where the lecturer never steps aside it will return a frame with
    the lecturer in it, which is no worse than the board crop it replaces.
    """
    import numpy as np

    stack = np.stack(crops).astype(np.float32)
    median = np.median(stack, axis=0)
    distances = [float(np.abs(c.astype(np.float32) - median).mean())
                 for c in crops]
    return int(min(range(len(crops)), key=distances.__getitem__))


def clean_crop(video_path: str | Path, board: dict, box,
               span: float = SEARCH_SPAN, count: int = SEARCH_FRAMES,
               model_path: str | None = None):
    """The least-occluded real frame of this region, as a BGR array.

    -> None when the video cannot be read or the box is degenerate, in which
    case the caller keeps whatever it already had.
    """
    import cv2

    x0, y0, x1, y1 = region_box_in_source(box, board)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        log.debug("source_crop: cannot open %s", video_path)
        return None

    centre = float(board.get("timestamp") or 0.0)
    crops, scores = [], []
    try:
        fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
        total = capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        duration = total / fps if fps else None

        for when in _candidate_times(board, span, count, duration):
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(round(when * fps)))
            ok, frame = capture.read()
            if not ok or frame is None:
                continue
            height, width = frame.shape[:2]
            window = (max(0, x0), max(0, y0), min(width, x1), min(height, y1))
            crop = frame[window[1]:window[3], window[0]:window[2]]
            if not crop.size or crop.shape[0] < 2 or crop.shape[1] < 2:
                continue
            crops.append(crop)
            # Ties broken towards the board's own timestamp, so an
            # unobstructed region keeps the frame the rest of the pipeline
            # already agreed was representative of this board.
            scores.append((_person_coverage(frame, window, model_path),
                           abs(when - centre)))
    finally:
        capture.release()

    if not crops:
        return None
    shape = crops[0].shape
    pairs = [(c, s) for c, s in zip(crops, scores) if c.shape == shape]
    crops, scores = [p[0] for p in pairs], [p[1] for p in pairs]
    if len(crops) == 1:
        return crops[0]

    if all(coverage is not None for coverage, _ in scores):
        best = int(min(range(len(crops)), key=lambda i: scores[i]))
        log.debug("source_crop: chose frame %d of %d, person covers %.1f%% "
                  "of it (worst %.1f%%)", best, len(crops),
                  scores[best][0] * 100,
                  max(s[0] for s in scores) * 100)
        return crops[best]

    return crops[_median_choice(crops)]


class FigureSource:
    """Clean figure images for one cached lecture, made on demand.

    Built from the cache directory alone so it works on lectures that were
    processed before this existed: nothing is recomputed except the crops
    themselves, and those are written to `figures/` and reused.
    """

    #: Where the pipeline keeps the segmenter. Looked up rather than
    #: configured because this runs at export time, from a cache directory,
    #: with no pipeline context to ask.
    DEFAULT_MODEL = Path("models") / "selfie_segmenter.tflite"

    def __init__(self, cache_dir: str | Path, model_path: str | None = None):
        self.cache_dir = Path(cache_dir)
        self.out_dir = self.cache_dir / "figures"
        if model_path is None and self.DEFAULT_MODEL.exists():
            model_path = str(self.DEFAULT_MODEL)
        self.model_path = model_path
        self._boards: dict[int, dict] | None = None
        self._boxes: dict[tuple[int, int], list] | None = None
        self._video: str | None = None
        self._failed = False

    def _load(self) -> bool:
        if self._boards is not None:
            return not self._failed
        self._boards, self._boxes = {}, {}
        try:
            boards = json.loads(
                (self.cache_dir / "board_preprocess.json").read_text(
                    encoding="utf-8"))["boards"]
            routes = json.loads(
                (self.cache_dir / "board_route.json").read_text(
                    encoding="utf-8"))["routes"]
            keyframes = json.loads(
                (self.cache_dir / "keyframes.json").read_text(encoding="utf-8"))
        except (OSError, ValueError, KeyError) as exc:
            log.debug("source_crop: no usable cache in %s (%s)",
                      self.cache_dir, exc)
            self._failed = True
            return False

        self._video = keyframes.get("video_path")
        if not self._video or not Path(self._video).exists():
            log.info("source_crop: source video missing, keeping board crops")
            self._failed = True
            return False

        # Where each board state ends: where the next one begins. Without
        # this the search can wander onto the following slide and publish
        # its diagram under this one's caption.
        ordered = sorted(boards, key=lambda b: float(b.get("timestamp") or 0))
        for current, following in zip(ordered, ordered[1:]):
            current["state_end"] = float(
                following.get("state_start")
                if following.get("state_start") is not None
                else following.get("timestamp") or 0.0)

        self._boards = {int(b["index"]): b for b in boards}
        for route in routes:
            index = int(route["index"])
            for order, region in enumerate(route.get("regions") or []):
                if region.get("box"):
                    self._boxes[(index, order)] = region["box"]
        return True

    @staticmethod
    def _identify(path: str) -> tuple[int, int] | None:
        """`.../regions/board_008_r01.png` -> (8, 1)."""
        stem = Path(path).stem
        try:
            board, region = stem.split("_r")
            return int(board.split("_")[1]), int(region)
        except (ValueError, IndexError):
            return None

    def display_path(self, region_path: str) -> str:
        """The path to show for this region: a clean frame, or the original.

        Falling back to the region crop rather than failing is deliberate -
        a slightly worse picture is a far better outcome than a missing one,
        and the caller cannot tell the difference.
        """
        if not self._load():
            return region_path
        key = self._identify(region_path)
        if key is None or key[0] not in self._boards or key not in self._boxes:
            return region_path

        self.out_dir.mkdir(parents=True, exist_ok=True)
        target = self.out_dir / f"{Path(region_path).stem}.png"
        if target.exists():
            return str(target)

        crop = clean_crop(self._video, self._boards[key[0]], self._boxes[key],
                          model_path=self.model_path)
        if crop is None:
            return region_path
        import cv2
        if not cv2.imwrite(str(target), crop):
            return region_path
        return str(target)
