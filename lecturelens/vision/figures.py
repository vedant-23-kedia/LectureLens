"""Choosing which board figures are worth putting in the notes.

The diagram expert keeps a crop for every region the router calls a figure,
which on a slide deck is a lot of crops: one physics lecture produced sixty
across twelve sections, five of them in a single section. Most are the same
figure photographed again on the next board, because the lecturer left it on
screen while talking - the keyframe detector is right to keep those boards,
and the notes are wrong to print the figure five times.

Two rules decide what survives, in this order:

1. **Drop near-duplicates.** Two crops that look the same are the same
   figure, and the later one usually has more drawn on it, so the last of a
   run is kept rather than the first.
2. **Cap what is left.** Past three or four figures a section stops being
   notes and becomes a contact sheet. The cap is a readability judgement, not
   a claim that the rest are duplicates, so it keeps the largest - a figure
   occupying more of the board is more likely to be the one being discussed.

Comparison is by the same downscaled grey SSIM the keyframe detector uses, so
"looks the same" means one thing throughout the project.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

log = logging.getLogger(__name__)

#: Above this SSIM two crops are treated as the same figure. Deliberately
#: strict: wrongly dropping a figure the reader needed costs more than
#: printing one twice.
SAME_FIGURE = 0.88

#: Figures per section before the notes read as a contact sheet.
MAX_PER_SECTION = 3


#: A figure smaller than this in either direction is a fragment, not a
#: picture. Measured against what was actually published: crops of 103x27 and
#: 36x106 pixels reached the page, where they print as a smear a centimetre
#: wide and tell the reader nothing.
MIN_SIDE = 90

#: Width over height, or its reciprocal. A real diagram is not a ribbon.
#: `21x216` and `18x211` were published; both are slivers of a slide edge.
MAX_ASPECT = 7.0

#: Canny edge density below which a crop carries no visible content. Two
#: published figures scored under 0.004 and are, to the eye, blank - the
#: remains of a region where the lecturer was erased and the patch filled.
MIN_EDGE_DENSITY = 0.006


def carries_content(path: str) -> bool:
    """Is there a picture here at all?

    Three ways a crop reaches the page carrying nothing: it is too small to
    read, it is a sliver of an edge rather than a figure, or it is the
    flattened patch left where a person was removed. The first two are
    geometry and the third is measured as edge density, because a flattened
    patch is smooth and anything drawn is not.

    An unreadable image counts as content so that a missing file or an
    unsupported format never silently empties the notes - the gate is here to
    drop blanks, not to be another way for figures to disappear.
    """
    import cv2

    image = cv2.imread(str(path))
    if image is None:
        return True

    height, width = image.shape[:2]
    if min(height, width) < MIN_SIDE:
        log.debug("figure %s: %dx%d is below the minimum side", path, width, height)
        return False
    if max(width / max(height, 1), height / max(width, 1)) > MAX_ASPECT:
        log.debug("figure %s: %dx%d is a sliver", path, width, height)
        return False

    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    density = float(cv2.Canny(grey, 50, 150).mean()) / 255.0
    if density < MIN_EDGE_DENSITY:
        log.debug("figure %s: edge density %.4f, nothing visible", path, density)
        return False
    return True


def _load_grey(path: str):
    import cv2

    image = cv2.imread(str(path))
    if image is None:
        return None
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # One fixed size, so SSIM can compare any two crops regardless of how the
    # region segmenter cut them.
    return cv2.resize(grey, (128, 128), interpolation=cv2.INTER_AREA)


def looks_same(first, second) -> float:
    """SSIM between two prepared crops; 1.0 is identical."""
    from skimage.metrics import structural_similarity

    if first is None or second is None:
        return 0.0
    return float(structural_similarity(first, second))


def image_path(item: dict) -> str | None:
    content = item.get("content")
    if isinstance(content, dict) and content.get("image"):
        return str(content["image"])
    return str(item["path"]) if item.get("path") else None


def area(item: dict) -> float:
    content = item.get("content")
    if isinstance(content, dict) and content.get("area_fraction") is not None:
        return float(content["area_fraction"])
    return float(item.get("area_fraction") or 0.0)


def select_figures(diagrams: list[dict], max_per_section: int = MAX_PER_SECTION,
                   same: float = SAME_FIGURE) -> list[dict]:
    """The figures worth showing, in the order they appeared."""
    # Blanks and slivers go first, before deduplication: two blank crops are
    # near-identical, so letting them through to the SSIM pass would merge
    # them into one blank crop and publish it.
    diagrams = [item for item in diagrams
                if carries_content(image_path(item) or "")]
    if len(diagrams) <= 1:
        return list(diagrams)

    prepared = [(item, _load_grey(image_path(item) or "")) for item in diagrams]

    # Keep the last of each run of near-identical crops: a figure being drawn
    # gains detail as the lecturer talks, so the later crop is the fuller one.
    deduped: list[tuple[dict, object]] = []
    for item, grey in prepared:
        if deduped and looks_same(deduped[-1][1], grey) >= same:
            deduped[-1] = (item, grey)
            continue
        deduped.append((item, grey))

    dropped = len(diagrams) - len(deduped)
    if dropped:
        log.debug("figures: %d near-duplicate(s) dropped", dropped)

    if len(deduped) <= max_per_section:
        return [item for item, _ in deduped]

    # Too many distinct figures: keep the largest, then restore reading order.
    ranked = sorted(deduped, key=lambda pair: -area(pair[0]))[:max_per_section]
    keep = {id(item) for item, _ in ranked}
    log.debug("figures: capped %d distinct to %d", len(deduped), max_per_section)
    return [item for item, _ in deduped if id(item) in keep]


def figure_caption(labels: list[str] | None, section_title: str = "",
                   max_labels: int = 6, max_chars: int = 110) -> str:
    """A caption for a figure, from whatever is actually known about it.

    The honest order is: the text OCR found inside the figure, then the
    section it belongs to, then nothing useful. Nothing here looks at the
    picture, so the caption never claims to know what is drawn - "Board
    diagram" is a poor caption but a true one, and inventing "A ray diagram
    showing reflection" from the surrounding prose would caption some figures
    wrongly and the reader could not tell which.
    """
    from lecturelens.experts.notes import is_attribution

    cleaned = [
        str(label).strip() for label in (labels or [])
        if str(label).strip() and not is_attribution(str(label))
        and is_caption_worthy(str(label))
    ]
    if cleaned:
        caption = ", ".join(cleaned[:max_labels])
        if len(caption) > max_chars:
            caption = caption[:max_chars].rsplit(",", 1)[0].rstrip(" ,") + "…"
        return caption

    title = (section_title or "").strip()
    return f"Figure from the board — {title}" if title else "Figure from the board"


#: A label has to be a word before it can be part of a caption. These are the
#: shapes that were not, taken from one physics lecture's output: a stray
#: delimiter, a fragment of a broken brace, a bare figure letter. Published as
#: captions they produced `*>*` and `*F1}, (a), (b)*` under real diagrams.
_CAPTION_JUNK = re.compile(r"""
    ^[^0-9A-Za-z]*$          # nothing but punctuation
  | [{}\\$]                  # a leftover of LaTeX, or a broken brace
  | ^\(?[a-z]\)?$            # (a), (b) - a figure letter, not a caption
""", re.VERBOSE)


def is_caption_worthy(label: str) -> bool:
    """Would this label tell a reader anything about the figure?

    A caption's job is to let someone scanning the page know which figure they
    are looking at. OCR inside a diagram returns axis letters, stray glyphs
    and brace fragments alongside the real labels, and joining everything gave
    captions like `>` and `F1}, (a), (b)` - worse than no caption, because
    they look like content and carry none.

    Deliberately permissive about single real words: `Object`, `Mirror` and
    `Focus` are short, uninformative alone, and genuinely what is written on
    the diagram, so they stay. The test is whether the label is a word, not
    whether it is a good one.
    """
    text = (label or "").strip()
    if len(text) < 2:
        return False
    if _CAPTION_JUNK.search(text):
        return False
    return bool(re.search(r"[A-Za-z]{2,}", text))


def relative_image_path(path: str, base: Path | None) -> str:
    """A path the exported Markdown can still resolve if it is moved.

    An absolute Windows path in a .md file breaks the moment the notes are
    opened anywhere else, which is the normal fate of exported notes.
    """
    if not base:
        return Path(path).as_posix()
    try:
        return Path(path).resolve().relative_to(Path(base).resolve()).as_posix()
    except (ValueError, OSError):
        return Path(path).as_posix()
