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
    end = board.get("state_end")

    if end is not None:
        # The whole state, not a window around the keyframe. A keyframe sits
        # at the *end* of its state, and a preprocessed board is a median
        # across the whole of it, so the two need not show the same thing:
        # on one economics board the state runs 74s to 122s, the slide is up
        # for the first forty seconds of it, and the keyframe at 122s caught
        # the blackboard after the slide had gone. Sampling eight seconds
        # either side of the keyframe searched only the part of the state
        # that does not contain the board being published.
        low, high = max(0.0, start), float(end)
    else:
        low, high = max(start, centre - span, 0.0), centre + span

    if duration:
        high = min(high, duration - 0.1)
    if high <= low:
        return [centre]
    step = (high - low) / max(1, count - 1)
    return [low + step * i for i in range(count)]


def _person_in(frame, window, model_path: str | None):
    """-> (share of `window` a person covers, that person's mask in it).

    Both, because the share decides which frame to keep and the mask decides
    which pixels may be compared between frames. `(None, None)` when no
    segmentation model is installed, which is the signal to fall back.
    """
    if not model_path:
        return None, None
    from lecturelens.vision.board_preprocess import person_mask

    mask = person_mask(frame, model_path=model_path)
    if mask is None:
        return None, None
    x0, y0, x1, y1 = window
    patch = mask[y0:y1, x0:x1]
    if not patch.size:
        return 0.0, None
    return float(patch.mean()), patch


def _person_coverage(frame, window, model_path: str | None) -> float | None:
    """How much of `window` the segmenter says a person is standing in."""
    return _person_in(frame, window, model_path)[0]


def _same_board_as_keyframe(board: dict, box, crops, masks,
                            model_path: str | None) -> list[int] | None:
    """Indices of the crops showing what this board's keyframe shows.

    The keyframe is the moment the rest of the pipeline settled on as this
    board, so it is the authority on what the board contains - and the
    search now spans the whole board state, which is long enough to include
    other things. On one economics board the state runs 74s to 122s, the
    slide goes up near the end of it, and most of the state is the blank
    board the lecturer wrote numbers on afterwards. Choosing by what most
    frames show published the blank board; choosing by what the keyframe
    shows publishes the slide.

    -> None when there is no keyframe to compare against, which is the
    signal to fall back to the frames' own agreement.
    """
    import cv2

    keyframe = cv2.imread(str(board.get("source_keyframe") or ""))
    if keyframe is None:
        return None
    x0, y0, x1, y1 = box
    height, width = keyframe.shape[:2]
    window = (max(0, x0), max(0, y0), min(width, x1), min(height, y1))
    reference = keyframe[window[1]:window[3], window[0]:window[2]]
    if reference.size == 0 or reference.shape != crops[0].shape:
        return None
    _, reference_mask = _person_in(keyframe, window, model_path)
    baseline = _ink_density(reference, reference_mask)
    if baseline <= 0:
        return None

    kept = []
    for i, crop in enumerate(crops):
        ignore = None
        if reference_mask is not None and masks[i] is not None:
            ignore = reference_mask | masks[i]
        elif reference_mask is not None:
            ignore = reference_mask
        ratio = _ink_density(crop, ignore) / baseline
        if INK_BAND[0] <= ratio <= INK_BAND[1]:
            kept.append(i)
    return kept or None


def _majority_content(crops, masks) -> list[int]:
    """Indices of the crops that agree with most of the others.

    Whatever most frames show is what the board shows. A board state can
    outlast the slide inside it, and the minority that caught a different
    slide would otherwise be eligible to be published as this board.

    Comparison ignores the pixels either frame has a person in, because the
    frames worth having are precisely the ones that differ where somebody
    was standing - comparing them whole would reject them for being clean.
    """
    import numpy as np

    count = len(crops)
    if count < 3:
        return list(range(count))

    similarity = np.ones((count, count), dtype=float)
    for i in range(count):
        for j in range(i + 1, count):
            ignore = None
            if masks[i] is not None and masks[j] is not None:
                ignore = masks[i] | masks[j]
            value = _content_similarity(crops[i], crops[j], ignore)
            similarity[i, j] = similarity[j, i] = value

    # Median agreement with the others, so one outlier cannot drag a frame
    # out of the majority it belongs to.
    agreement = [float(np.median(np.delete(similarity[i], i)))
                 for i in range(count)]
    kept = [i for i, a in enumerate(agreement) if a >= MIN_CONTENT_SIMILARITY]
    # Never return nothing: with no majority at all, every frame is as good
    # a guess as the next and the person gate decides.
    return kept or list(range(count))


#: How much of a chosen crop a person may cover before it is not a figure.
#: One published "diagram" in the physics notes was a close-up of the
#: lecturer's arm: the region segmenter had found an edge, the content gate
#: saw plenty of edge density, and nothing in the chain asked whether the
#: thing in the picture was a person.
#:
#: Measured over all 50 published figures, and the two populations do not
#: overlap at all: 48 real figures run from 0.000 to 0.172, and the two
#: photographs of the lecturer sit at 0.437 and 0.444. Anything from 0.18 to
#: 0.43 separates them, so this is the middle of the gap rather than an edge
#: of it. The first attempt used 0.45 and caught neither.
MAX_PERSON_SHARE = 0.30

#: How much a candidate frame may differ from the *other candidates*,
#: outside the people in them, before it is a different slide.
#:
#: The search exists to find a moment when the lecturer has stepped aside,
#: and a board state can outlast the slide inside it: on one economics board
#: the search returned a frame from before the slide animated in, showing an
#: empty blackboard where the transcription bundle promised the slide.
#:
#: The candidates are compared against each other rather than against the
#: board's own keyframe, which was the first attempt and does not work. A
#: preprocessed board is built from a median across its whole state, so on
#: that same economics board the keyframe - the last moment of the state -
#: shows the blackboard while the board image shows the slide that was up
#: for the minute before it. Measured against that keyframe, the *correct*
#: frames are the ones that look wrong. The frames themselves are the better
#: authority: whatever most of them show is what the board shows.
MIN_CONTENT_SIMILARITY = 0.55


#: How much ink a candidate may have, relative to the keyframe, and still
#: be the same board. Measured on the economics board whose state runs 74s
#: to 122s: the keyframe scores 0.0252, the one other frame showing the same
#: slide scores 0.86 of that, the seven frames of blank board afterwards
#: score 0.35 to 0.47, and a frame of an entirely different slide scores
#: 2.71. The upper bound is loose because a frame where the lecturer has
#: stepped aside reveals text the keyframe had hidden, and more ink than the
#: keyframe is exactly what this search is looking for.
INK_BAND = (0.60, 2.00)


def _ink_density(crop, ignore=None) -> float:
    """Share of the crop that is an edge - text, lines, anything drawn.

    SSIM cannot do this job and was tried first. A projected slide on a dark
    board covers a small fraction of the pixels, so its presence or absence
    barely moves a structural comparison: on that economics board every
    candidate scored between 0.77 and 0.82 against the keyframe, blank board
    and slide alike. Edges see the text because the text is what the edges
    are.
    """
    import cv2

    if crop is None or crop.size == 0:
        return 0.0
    grey = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(grey, 60, 160) > 0
    if ignore is not None and ignore.shape == edges.shape:
        edges = edges & ~ignore
    return float(edges.mean())


def _content_similarity(first, second, ignore=None) -> float:
    """SSIM between two crops, over the pixels `ignore` does not cover.

    Masked rather than plain, because the whole point of the search is that
    the crops differ where a person was standing. Comparing them directly
    would reject exactly the frames worth having.
    """
    import cv2
    import numpy as np
    from skimage.metrics import structural_similarity

    if first is None or second is None or first.shape != second.shape:
        return 0.0
    grey_a = cv2.cvtColor(first, cv2.COLOR_BGR2GRAY)
    grey_b = cv2.cvtColor(second, cv2.COLOR_BGR2GRAY)
    if ignore is not None and ignore.shape == grey_a.shape and ignore.any():
        if ignore.mean() > 0.9:
            # Nothing left to compare; treat as unknown rather than as a
            # mismatch, so a region that is almost all person is decided by
            # the person gate instead of this one.
            return 1.0
        fill_a = float(np.median(grey_a[~ignore]))
        fill_b = float(np.median(grey_b[~ignore]))
        grey_a = grey_a.copy(); grey_a[ignore] = fill_a
        grey_b = grey_b.copy(); grey_b[ignore] = fill_b
    size = (160, 160)
    grey_a = cv2.resize(grey_a, size, interpolation=cv2.INTER_AREA)
    grey_b = cv2.resize(grey_b, size, interpolation=cv2.INTER_AREA)
    return float(structural_similarity(grey_a, grey_b))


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
               model_path: str | None = None, with_stats: bool = False):
    """The least-occluded real frame of this region, as a BGR array.

    -> None when the video cannot be read or the box is degenerate, in which
    case the caller keeps whatever it already had. With `with_stats`, returns
    `(crop, person_share)` instead, so a caller can refuse a "figure" that
    turns out to be a photograph of the lecturer.

    Candidates that have drifted onto different slide content are discarded
    before the choice is made; see `MIN_CONTENT_SIMILARITY`.
    """
    import cv2

    def answer(crop, share):
        return (crop, share) if with_stats else crop

    x0, y0, x1, y1 = region_box_in_source(box, board)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return answer(None, 0.0)

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        log.debug("source_crop: cannot open %s", video_path)
        return answer(None, 0.0)

    centre = float(board.get("timestamp") or 0.0)
    crops, scores, masks = [], [], []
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
            share, mask = _person_in(frame, window, model_path)
            masks.append(mask)
            crops.append(crop)
            # Ties broken towards the board's own timestamp, so an
            # unobstructed region keeps the frame the rest of the pipeline
            # already agreed was representative of this board.
            scores.append((share, abs(when - centre)))
    finally:
        capture.release()

    if not crops:
        return answer(None, 0.0)
    shape = crops[0].shape
    keep = [i for i, c in enumerate(crops) if c.shape == shape]
    crops = [crops[i] for i in keep]
    scores = [scores[i] for i in keep]
    masks = [masks[i] for i in keep]
    if len(crops) == 1:
        return answer(crops[0], scores[0][0] or 0.0)

    agreed = _same_board_as_keyframe(board, (x0, y0, x1, y1), crops, masks,
                                     model_path)
    if agreed is None:
        agreed = _majority_content(crops, masks)
    if agreed and len(agreed) < len(crops):
        log.debug("source_crop: %d of %d frames show different content; "
                  "dropped", len(crops) - len(agreed), len(crops))
        crops = [crops[i] for i in agreed]
        scores = [scores[i] for i in agreed]

    if all(coverage is not None for coverage, _ in scores):
        best = int(min(range(len(crops)), key=lambda i: scores[i]))
        log.debug("source_crop: chose frame %d of %d, person covers %.1f%% "
                  "of it (worst %.1f%%)", best, len(crops),
                  scores[best][0] * 100,
                  max(s[0] for s in scores) * 100)
        return answer(crops[best], scores[best][0])

    chosen = _median_choice(crops)
    return answer(crops[chosen], scores[chosen][0] or 0.0)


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
        self._rejected = set()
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

    #: Regions the person gate rejected, so the answer is stable across the
    #: two calls a caller makes (once to decide, once to place the image).
    _rejected: set

    def display_path(self, region_path: str) -> str | None:
        """The path to show for this region, or None if it is not a figure.

        Falling back to the region crop rather than failing is deliberate -
        a slightly worse picture is a far better outcome than a missing one,
        and the caller cannot tell the difference.

        None means something else: the picture is of the lecturer. One
        published "diagram" in the physics notes was a close-up of his arm.
        The region segmenter had found an edge and the content gate had seen
        plenty of edge density, because nothing in that chain asks whether
        the thing in the picture is a person. Here the segmenter has already
        been run to choose the frame, so the answer is free.
        """
        if not self._load():
            return region_path
        key = self._identify(region_path)
        if key is None or key[0] not in self._boards or key not in self._boxes:
            return region_path
        if region_path in self._rejected:
            return None

        self.out_dir.mkdir(parents=True, exist_ok=True)
        target = self.out_dir / f"{Path(region_path).stem}.png"
        if target.exists():
            return str(target)

        crop, person_share = clean_crop(
            self._video, self._boards[key[0]], self._boxes[key],
            model_path=self.model_path, with_stats=True)
        if crop is None:
            return region_path
        if person_share is not None and person_share > MAX_PERSON_SHARE:
            log.info("source_crop: %s is %.0f%% person, not a figure",
                     Path(region_path).name, person_share * 100)
            self._rejected.add(region_path)
            return None
        import cv2
        if not cv2.imwrite(str(target), crop):
            return region_path
        return str(target)
