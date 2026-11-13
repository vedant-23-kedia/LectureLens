"""Splitting a board into regions before anything tries to read it.

Phase 3 originally routed and read a board as one image. That works for a
slide - a single column of printed text - and fails completely on a real
whiteboard, which is not one thing:

    +----------------------------------+------------------+
    | DERIVATIVES (RATE OF CHANGE)     |  d/dx (c) = 0    |
    |                                  |  d/dx (x^n) =    |
    |  y = (x^2-5)^3 (x^2+3)^2         |      n x^(n-1)   |
    |      ------------------          |  ...             |
    |        (2x^3 - x^2)^5            |                  |
    +----------------------------------+------------------+
      handwritten derivation              formula table

Measured on the reference handwriting lecture, reading that whole frame gave
TrOCR hallucinated English prose ("receives a research statement in
California") and pix2tex a degenerate repeating LaTeX string. Neither model was
broken; both were handed the wrong unit of work. TrOCR recognises **one line**
and pix2tex **one equation** - neither is a detector, so the detection has to
happen here.

The method is classical document layout analysis, in three steps:

1. **Rule removal.** Long straight strokes are table rules and underlines, not
   text. They are removed first because a single vertical rule between two
   columns bridges them into one component and undoes step 2.
2. **Column split.** Ink is projected onto the x-axis; a wide band with no ink
   that runs the height of the board is a column gutter. Splitting here is what
   stops a derivation line and a formula-table row - which share a y-range but
   nothing else - from being cropped into one strip.
3. **Block grouping inside each column.** Characters are smeared horizontally
   into lines (run-length smearing), connected components give line boxes, and
   lines that are vertically close and horizontally aligned merge into a block.

A region is the unit everything downstream works on: the router classifies it,
one expert reads it, and the crop is saved - which is also how the training set
for the fine-tuned router gets built, without anyone cropping by hand.

No learning here on purpose. Layout is geometry, the rules are inspectable, and
a wrong region can be traced to the step that produced it.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, asdict

import numpy as np

log = logging.getLogger(__name__)


@dataclass
class Region:
    """One readable block of a board, in pixel coordinates."""

    box: tuple[int, int, int, int]      # x0, y0, x1, y1
    column: int                          # which column strip it came from
    order: int                           # reading order over the whole board
    ink_fraction: float                  # ink pixels / box area
    area_fraction: float                 # box area / board area
    lines: int                           # text lines detected inside

    @property
    def width(self) -> int:
        return self.box[2] - self.box[0]

    @property
    def height(self) -> int:
        return self.box[3] - self.box[1]

    @property
    def aspect(self) -> float:
        return self.width / self.height if self.height else 0.0

    def crop(self, image: np.ndarray) -> np.ndarray:
        x0, y0, x1, y1 = self.box
        return image[y0:y1, x0:x1]

    def to_dict(self) -> dict:
        data = asdict(self)
        data["box"] = list(self.box)
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "Region":
        data = dict(data)
        data["box"] = tuple(data["box"])
        return cls(**data)


def ink_mask(image: np.ndarray) -> np.ndarray:
    """Binary mask where 255 is ink, whatever the board's polarity.

    Adaptive rather than global thresholding: board lighting falls off towards
    the edges, and a global cutoff turns the dim corner of a whiteboard into
    solid ink.
    """
    import cv2

    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    binary = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 15
    )
    # Ink is the minority class on any real board. If the threshold picked the
    # surface instead, flip it rather than trusting the polarity flag.
    if binary.mean() > 127:
        binary = 255 - binary
    return binary


def find_rules(
    mask: np.ndarray, min_length_fraction: float = 0.35, wobble: int = 5
) -> tuple[np.ndarray, np.ndarray]:
    """Isolate long straight strokes: (horizontal, vertical) masks.

    Morphological opening with a long thin kernel keeps only runs that survive
    it, which is what a ruled line is and a letter is not.

    `wobble` is why this is not the textbook one-liner. A printed table rule is
    straight to the pixel; a line drawn on a whiteboard with a marker is not. On
    the reference handwriting lecture the column divider drifts a few pixels
    across its length, so a strictly 1-pixel-wide kernel found the board's own
    frame edge and missed the divider the lecturer actually drew. Smearing by
    `wobble` first absorbs the drift, and the result is intersected back with a
    dilation of the original so the rule stays where it was drawn.
    """
    import cv2

    height, width = mask.shape
    h_len = max(12, int(width * min_length_fraction))
    v_len = max(12, int(height * min_length_fraction))
    span = max(1, wobble)

    smeared_v = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_RECT, (span, 1)))
    vertical = cv2.morphologyEx(
        smeared_v, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_len))
    )
    smeared_h = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_RECT, (1, span)))
    horizontal = cv2.morphologyEx(
        smeared_h, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (h_len, 1))
    )

    # Keep only what overlaps real ink, so the smear cannot invent a rule in
    # blank space between two separate strokes.
    grown = cv2.dilate(mask, np.ones((span, span), np.uint8))
    return cv2.bitwise_and(horizontal, grown), cv2.bitwise_and(vertical, grown)


def remove_rules(mask: np.ndarray, min_length_fraction: float = 0.35) -> np.ndarray:
    """Erase long straight strokes - table rules, underlines, board edges.

    They are structure, not content. Call `rule_cuts` *before* this if the
    structure matters, because a vertical rule is often the only thing marking
    where one column ends and the next begins.
    """
    import cv2

    horizontal, vertical = find_rules(mask, min_length_fraction)
    rules = cv2.bitwise_or(horizontal, vertical)
    # Dilate slightly so the anti-aliased edge of a rule goes with it.
    rules = cv2.dilate(rules, np.ones((3, 3), np.uint8), iterations=1)
    return cv2.bitwise_and(mask, cv2.bitwise_not(rules))


def rule_spans(
    mask: np.ndarray, min_height_fraction: float = 0.35, wobble: int = 5
) -> list[tuple[int, int, int]]:
    """Vertical rules as (x, y0, y1) - where each one is and how far it reaches.

    The y-extent matters as much as the x position. A divider usually covers
    only part of the board's height, so treating it as a full-height cut slices
    whatever sits below it; and conversely, two blocks that merely touch may
    still be separate columns if a rule runs between them at that height.
    """
    import cv2

    height, width = mask.shape
    _, vertical = find_rules(mask, min_height_fraction, wobble=wobble)
    count, _, stats, centroids = cv2.connectedComponentsWithStats(
        vertical, connectivity=8
    )
    max_width = max(6, int(width * 0.01)) + 2 * wobble

    spans: list[tuple[int, int, int]] = []
    for i in range(1, count):
        _, y, w, h, _ = stats[i]
        if h >= height * min_height_fraction and w <= max_width and h >= 6 * w:
            spans.append((int(round(centroids[i][0])), int(y), int(y + h)))
    return sorted(spans)


def rule_cuts(
    mask: np.ndarray, min_height_fraction: float = 0.35, wobble: int = 5
) -> list[int]:
    """x positions where a tall vertical rule divides the board into columns.

    On a handwritten board the columns often *touch*: the reference handwriting
    lecture has a derivation whose longest line runs to within 15px of the
    formula table beside it, so there is no whitespace gutter to find. What
    there is, is the vertical line the lecturer drew to separate them. Treating
    that line as a column boundary - rather than deleting it as noise - is what
    makes the split work on a real board.
    """
    import cv2

    # Tall, thin, and far taller than wide; the smear widens a rule by up to
    # `wobble` on each side, so a 3px line comes back 9px wide and the width
    # bound in rule_spans allows for it.
    return sorted({x for x, _, _ in rule_spans(mask, min_height_fraction, wobble)})


def find_columns(
    mask: np.ndarray,
    min_gutter_fraction: float = 0.04,
    ink_floor: float = 0.002,
    min_column_fraction: float = 0.08,
    extra_cuts: list[int] | None = None,
) -> list[tuple[int, int]]:
    """Split the board at vertical gutters: (x0, x1) strips, left to right.

    A gutter is a run of columns whose ink is at or below `ink_floor` of the
    busiest column, at least `min_gutter_fraction` of the board wide. Narrower
    gaps are word spacing, so the threshold is what separates "two columns" from
    "one column with spaces in it".
    """
    height, width = mask.shape
    profile = (mask > 0).sum(axis=0).astype(np.float32)
    if profile.max() <= 0:
        return [(0, width)]

    # Emptiness is counted over *text lines*, not over raw pixel columns. A gap
    # between two words is empty for the whole height of the board too, so a
    # raw column profile splits "one continuous line of writing" into a dozen
    # columns. What separates a gutter from a word space is that a gutter is
    # empty on *every* line, while a word space is covered by the lines above
    # and below it. With fewer than two lines there is nothing to compare, so
    # the board is left as one column.
    bands = line_bands(mask)
    if len(bands) >= 2:
        occupancy = np.zeros(width, dtype=np.int32)
        for y0, y1 in bands:
            occupancy += (mask[y0:y1] > 0).any(axis=0).astype(np.int32)
        empty = occupancy == 0
    else:
        threshold = max(1.0, ink_floor * float(profile.max()))
        empty = profile <= threshold
    min_gutter = max(8, int(width * min_gutter_fraction))

    # Collect gutters wide enough to be real, ignoring the margins: a blank left
    # margin is not a gutter between two columns, it is just a margin.
    gutters: list[tuple[int, int]] = []
    start = None
    for x, is_empty in enumerate(empty):
        if is_empty and start is None:
            start = x
        elif not is_empty and start is not None:
            if x - start >= min_gutter:
                gutters.append((start, x))
            start = None
    if start is not None and width - start >= min_gutter:
        gutters.append((start, width))

    interior = [g for g in gutters if g[0] > 0 and g[1] < width]

    cuts = [0]
    for g0, g1 in interior:
        cuts.append((g0 + g1) // 2)
    for cut in extra_cuts or []:
        if 0 < cut < width:
            cuts.append(int(cut))
    cuts = sorted(set(cuts))
    cuts.append(width)

    # A strip too narrow to be a column is absorbed into its neighbour rather
    # than dropped: the board's own frame edge reads as a rule and would
    # otherwise cut off - and silently discard - the last few centimetres of
    # writing.
    min_width = max(16, int(width * min_column_fraction))
    columns: list[list[int]] = []
    for left, right in zip(cuts, cuts[1:]):
        if right <= left:
            continue
        if right - left < min_width and columns:
            columns[-1][1] = right
        else:
            columns.append([left, right])

    while len(columns) > 1 and columns[0][1] - columns[0][0] < min_width:
        columns[1][0] = columns[0][0]
        columns.pop(0)

    return [tuple(c) for c in columns] or [(0, width)]


def _smear(mask: np.ndarray, gap_fraction: float) -> np.ndarray:
    """Run-length smearing: join characters into lines, not lines into blocks."""
    import cv2

    width = mask.shape[1]
    kernel_w = max(4, int(width * gap_fraction))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_w, 3))
    return cv2.dilate(mask, kernel, iterations=1)


def _components(mask: np.ndarray, min_height: int, min_area: int) -> list[list[int]]:
    import cv2

    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    boxes = []
    for i in range(1, count):               # 0 is the background
        x, y, w, h, area = stats[i]
        if h < min_height or area < min_area:
            continue
        boxes.append([x, y, x + w, y + h])
    return boxes


def _merge_boxes(
    boxes: list[list[int]],
    line_gap: float,
    overlap: float,
    reference_height: float,
    same_line_only: bool = False,
    barriers: list[tuple[int, int, int]] | None = None,
    sliver_width: float | None = None,
) -> list[list[int]]:
    """Merge line boxes into blocks.

    Two boxes join when the vertical gap between them is within `line_gap`
    times `reference_height` *and* their x-ranges overlap by `overlap` of the
    narrower. The second test keeps a short caption under a figure from
    swallowing the paragraph beside it.

    The gap tolerance is measured against the board's *typical line height*,
    never against the heights of the two boxes being compared. Scaling it to the
    taller box makes merging self-reinforcing: every merge grows the block,
    which widens its own tolerance, and one whiteboard collapses into a single
    region covering 96% of the frame - which is exactly what happened before
    this was fixed.
    """
    tolerance = max(4.0, line_gap * reference_height)
    # Side-by-side pieces of one line may sit further apart than two stacked
    # lines do - a wide word space, a tab stop, the gap either side of an "=".
    side_gap = max(6.0, 1.6 * reference_height)

    def separated_by_a_rule(a: list[int], b: list[int]) -> bool:
        """True if a drawn rule runs between these two boxes, at their height.

        On a dense whiteboard the columns touch: the derivation's longest line
        reaches the formula table beside it, so by geometry alone they are one
        line and merge. The only thing that says otherwise is the line the
        lecturer drew between them - and only where that line actually runs,
        which is why the rule's y-extent is checked and not just its x.
        """
        centre_a = (a[0] + a[2]) / 2
        centre_b = (b[0] + b[2]) / 2
        low, high = sorted((centre_a, centre_b))
        top, bottom = max(a[1], b[1]), min(a[3], b[3])
        for x, y0, y1 in barriers or []:
            if low < x < high and y0 < bottom and top < y1:
                return True
        return False

    def joins(a: list[int], b: list[int]) -> bool:
        if separated_by_a_rule(a, b):
            return False
        # When a sliver width is given, this pass exists only to repair pieces
        # a column cut sliced off, so at least one side must actually be a
        # sliver. Without that limit the pass does far more than repair: the
        # marker tray along the bottom of the whiteboard is one wide strip
        # level with everything above it, and it bridged the derivation to the
        # formula table in a single merge.
        if sliver_width is not None:
            if min(a[2] - a[0], b[2] - b[0]) > sliver_width:
                return False
        y_gap = max(a[1], b[1]) - min(a[3], b[3])
        x_gap = max(a[0], b[0]) - min(a[2], b[2])

        # Same line, side by side. This case was missing, and its absence is
        # what left single glyphs as their own regions: two boxes beside each
        # other share no x-range at all, so a rule written in terms of
        # x-overlap can never join them. On the reference slide deck that left
        # 58 fragments of median size 60x60px, which CLIP quite reasonably
        # called equations and pix2tex turned into \mathbb{Z}.
        # `max(1, min(...))`, never `min(..., 1)`: the latter is always 1, which
        # makes the overlap tests vacuous - any single pixel of overlap passes -
        # and merges anything that is roughly level with anything else.
        y_overlap = min(a[3], b[3]) - max(a[1], b[1])
        shortest = max(1, min(a[3] - a[1], b[3] - b[1]))
        if y_overlap >= 0.5 * shortest and x_gap <= side_gap:
            return True
        if same_line_only:
            return False

        # Stacked lines forming a block.
        x_overlap = min(a[2], b[2]) - max(a[0], b[0])
        narrowest = max(1, min(a[2] - a[0], b[2] - b[0]))
        return y_gap <= tolerance and x_overlap >= overlap * narrowest

    merged: list[list[int]] = []
    for box in sorted(boxes, key=lambda b: (b[1], b[0])):
        for other in merged:
            if joins(box, other):
                other[0] = min(other[0], box[0])
                other[1] = min(other[1], box[1])
                other[2] = max(other[2], box[2])
                other[3] = max(other[3], box[3])
                break
        else:
            merged.append(list(box))

    # One pass rarely settles: a box merged late can now touch an earlier block.
    changed = True
    while changed and len(merged) > 1:
        changed = False
        for i in range(len(merged)):
            for j in range(i + 1, len(merged)):
                if joins(merged[i], merged[j]):
                    a, b = merged[i], merged[j]
                    a[0], a[1] = min(a[0], b[0]), min(a[1], b[1])
                    a[2], a[3] = max(a[2], b[2]), max(a[3], b[3])
                    merged.pop(j)
                    changed = True
                    break
            if changed:
                break
    return merged


def line_bands(
    mask: np.ndarray, min_ink_fraction: float = 0.04, min_height: int = 3
) -> list[tuple[int, int]]:
    """Row ranges holding text lines, by horizontal projection.

    The building block for both counting lines and telling a column gutter
    apart from a word space.
    """
    if mask.size == 0:
        return []
    profile = (mask > 0).sum(axis=1).astype(np.float32)
    if profile.max() <= 0:
        return []

    active = profile > max(1.0, min_ink_fraction * float(profile.max()))
    bands: list[tuple[int, int]] = []
    start = None
    for row, on in enumerate(active):
        if on and start is None:
            start = row
        elif not on and start is not None:
            if row - start >= min_height:
                bands.append((start, row))
            start = None
    if start is not None and len(active) - start >= min_height:
        bands.append((start, len(active)))
    return bands


def count_lines(mask: np.ndarray, min_ink_fraction: float = 0.04) -> int:
    """How many text lines are inside a region.

    Used as a shape cue, not as a crop: a one-line region is a heading or a
    single equation, a many-line region is a paragraph or a derivation.
    """
    return len(line_bands(mask, min_ink_fraction=min_ink_fraction))


def find_regions(
    image: np.ndarray,
    min_area_fraction: float = 0.0015,
    min_ink_fraction: float = 0.01,
    gap_fraction: float = 0.012,
    line_gap: float = 0.8,
    overlap: float = 0.35,
    min_gutter_fraction: float = 0.04,
    pad: int = 8,
    max_regions: int = 40,
) -> list[Region]:
    """Segment a preprocessed board image into readable regions.

    Returns regions in reading order: columns left to right, blocks top to
    bottom within a column. An empty board returns an empty list rather than one
    region covering nothing, so the caller can tell "no content" from "one
    block".
    """
    import cv2

    if image is None or image.size == 0:
        return []

    height, width = image.shape[:2]
    board_area = float(height * width)
    raw = ink_mask(image)
    # Read the column rules off the board *before* erasing them, then work on
    # the cleaned mask.
    spans = rule_spans(raw)
    cuts = sorted({x for x, _, _ in spans})
    mask = remove_rules(raw)

    columns = find_columns(
        mask, min_gutter_fraction=min_gutter_fraction, extra_cuts=cuts
    )
    log.debug("regions: %d column(s) at %s (rule cuts %s)", len(columns), columns, cuts)

    min_height = max(6, int(height * 0.012))
    min_area = max(40, int(board_area * min_area_fraction * 0.3))

    regions: list[Region] = []
    raw_boxes: list[list[int]] = []
    for x0, x1 in columns:
        strip = mask[:, x0:x1]
        boxes = _components(_smear(strip, gap_fraction), min_height, min_area)
        if not boxes:
            continue
        # The board's own text size, taken from the line boxes themselves, so a
        # dense whiteboard and a sparse slide each get their own tolerance.
        reference_height = float(np.median([b[3] - b[1] for b in boxes]))
        for box in _merge_boxes(boxes, line_gap, overlap, reference_height):
            # Plain ints, not numpy scalars: these boxes are cached as JSON and
            # np.intc is not serialisable.
            bx0 = int(max(0, x0 + box[0] - pad))
            by0 = int(max(0, box[1] - pad))
            bx1 = int(min(width, x0 + box[2] + pad))
            by1 = int(min(height, box[3] + pad))
            if bx1 > bx0 and by1 > by0:
                raw_boxes.append([bx0, by0, bx1, by1])

    # A column cut applies to the whole height, but the rule that produced it
    # usually does not: on the reference handwriting lecture the divider spans
    # the top two thirds, and below it the cut sliced a formula in half,
    # leaving a 30px sliver of "d/dx" as its own region. A final pass rejoins
    # what the cut separated.
    #
    # Same-line joins only. Allowing the stacked rule here merged the columns
    # straight back together - the whiteboard collapsed to one region per board
    # again - because pooling every column's boxes raises the median line
    # height and with it the vertical tolerance. Two halves of a sliced line
    # are side by side and a few pixels apart; two real columns are not.
    if raw_boxes:
        global_reference = float(np.median([b[3] - b[1] for b in raw_boxes]))
        raw_boxes = _merge_boxes(
            raw_boxes, line_gap, overlap, global_reference,
            same_line_only=True, barriers=spans,
            sliver_width=1.5 * global_reference,
        )

    for bx0, by0, bx1, by1 in raw_boxes:
        area = (bx1 - bx0) * (by1 - by0)
        if area < board_area * min_area_fraction:
            continue
        sub = mask[by0:by1, bx0:bx1]
        ink = float((sub > 0).mean())
        if ink < min_ink_fraction:
            continue
        centre = (bx0 + bx1) // 2
        column_index = next(
            (i for i, (c0, c1) in enumerate(columns) if c0 <= centre < c1), 0
        )
        regions.append(Region(
            box=(bx0, by0, bx1, by1),
            column=column_index,
            order=0,
            ink_fraction=round(ink, 4),
            area_fraction=round(area / board_area, 4),
            lines=count_lines(sub),
        ))

    # Reading order, and a cap so one noisy board cannot dominate a run. The cap
    # keeps the largest regions: speckle is small, content is not.
    regions.sort(key=lambda r: (r.column, r.box[1], r.box[0]))
    if len(regions) > max_regions:
        keep = sorted(regions, key=lambda r: r.area_fraction, reverse=True)[:max_regions]
        kept = {id(r) for r in keep}
        regions = [r for r in regions if id(r) in kept]
        log.debug("regions: capped to %d largest", max_regions)
    for order, region in enumerate(regions):
        region.order = order
    return regions


def regions_from_config(image: np.ndarray, config) -> list[Region]:
    """`find_regions` with every knob read from config.yaml."""
    get = config.get
    return find_regions(
        image,
        min_area_fraction=get("board_regions.min_area_fraction", 0.0015),
        min_ink_fraction=get("board_regions.min_ink_fraction", 0.01),
        gap_fraction=get("board_regions.gap_fraction", 0.012),
        line_gap=get("board_regions.line_gap", 0.8),
        overlap=get("board_regions.overlap", 0.35),
        min_gutter_fraction=get("board_regions.min_gutter_fraction", 0.04),
        pad=get("board_regions.pad", 8),
        max_regions=get("board_regions.max_regions", 40),
    )
