"""Tests for choosing which board figures reach the notes.

The problem these solve is not subtle: a lecturer leaves a diagram on screen
while talking, every board in that span captures it again, and one section of
a real lecture arrived with five near-identical crops of one figure.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from lecturelens.vision.figures import (
    MAX_PER_SECTION,
    area,
    figure_caption,
    image_path,
    looks_same,
    relative_image_path,
    select_figures,
)


def write_crop(tmp_path, name, fill, mark=None):
    """A crop big enough and marked enough to be a figure.

    The size is not arbitrary. `select_figures` now drops crops that carry
    nothing - too small to read, a sliver of an edge, or a flat patch left
    where a person was erased - so a fixture built at 80x120 is rejected
    before deduplication is reached, and these tests are about
    deduplication. The proportions match the shape of a real board crop.
    """
    import cv2

    image = np.full((240, 360, 3), fill, np.uint8)
    # A few strokes, not one block: the content gate measures edge density,
    # and a single filled rectangle on a flat field scores about as low as
    # the blank patches the gate exists to catch.
    for offset in range(0, 360, 24):
        cv2.line(image, (offset, 0), (offset, 240), (90, 90, 90), 1)
    if mark is not None:
        cv2.rectangle(image, (30, 30), (mark * 3, 180), (0, 0, 0), -1)
    path = tmp_path / name
    cv2.imwrite(str(path), image)
    return path


def diagram(path, labels=None, area_fraction=0.2):
    return {"label": "diagram",
            "content": {"image": str(path), "labels": labels or [],
                        "area_fraction": area_fraction}}


# ------------------------------------------------------------ deduplication

def test_near_identical_crops_collapse_to_one(tmp_path):
    """The five-crops-of-one-figure case."""
    items = [diagram(write_crop(tmp_path, f"c{i}.png", 200, mark=40))
             for i in range(5)]
    assert len(select_figures(items)) == 1


def test_the_later_crop_of_a_run_is_the_one_kept(tmp_path):
    """A figure gains detail while the lecturer draws on it, so the last
    capture is the fuller one."""
    first = diagram(write_crop(tmp_path, "a.png", 200, mark=40))
    second = diagram(write_crop(tmp_path, "b.png", 200, mark=41))
    kept = select_figures([first, second])
    assert len(kept) == 1
    assert kept[0]["content"]["image"].endswith("b.png")


def test_genuinely_different_figures_both_survive(tmp_path):
    a = diagram(write_crop(tmp_path, "a.png", 240, mark=20))
    b = diagram(write_crop(tmp_path, "b.png", 30, mark=100))
    assert len(select_figures([a, b])) == 2


def test_a_single_figure_is_left_alone(tmp_path):
    one = [diagram(write_crop(tmp_path, "a.png", 128, mark=30))]
    assert select_figures(one) == one


def test_no_figures_is_not_an_error():
    assert select_figures([]) == []


# -------------------------------------------------------------- the cap

def test_too_many_distinct_figures_are_capped(tmp_path):
    items = [diagram(write_crop(tmp_path, f"c{i}.png", 20 + i * 45, mark=20 + i * 12),
                     area_fraction=0.1 * (i + 1))
             for i in range(6)]
    kept = select_figures(items)
    assert len(kept) == MAX_PER_SECTION


def test_the_cap_keeps_the_largest_figures(tmp_path):
    """A figure covering more of the board is likelier to be the one being
    discussed."""
    items = [diagram(write_crop(tmp_path, f"c{i}.png", 20 + i * 45, mark=20 + i * 12),
                     area_fraction=0.05 * (i + 1))
             for i in range(6)]
    kept = select_figures(items)
    assert min(area(k) for k in kept) > 0.05


def test_the_cap_restores_reading_order(tmp_path):
    """Chosen by size, shown in the order the lecture drew them."""
    items = [diagram(write_crop(tmp_path, f"c{i}.png", 20 + i * 45, mark=20 + i * 12),
                     area_fraction=[0.5, 0.1, 0.4, 0.2, 0.3, 0.05][i])
             for i in range(6)]
    kept = [Path(image_path(k)).name for k in select_figures(items)]
    assert kept == sorted(kept)


# ------------------------------------------------------------- the caption

def test_ocr_labels_make_the_caption():
    assert figure_caption(["Object", "Mirror"]) == "Object, Mirror"


def test_without_labels_the_caption_names_the_section():
    """Honest rather than invented: nothing here has looked at the picture,
    so a caption describing what is drawn would be a guess the reader cannot
    check."""
    caption = figure_caption([], "Reflection from plane mirrors")
    assert "Reflection from plane mirrors" in caption


def test_without_labels_or_a_title_it_says_only_what_it_knows():
    assert figure_caption([], "") == "Figure from the board"


def test_the_presenters_handle_is_not_a_caption():
    assert figure_caption(["shreyas_vedantu"], "Mirrors").startswith("Figure from")


def test_only_the_first_few_labels_are_used():
    """OCR returns every scrap of text inside a figure; a caption identifies
    it rather than reprinting it."""
    caption = figure_caption([f"label {i}" for i in range(20)])
    assert caption.count(",") < 20
    assert "label 0" in caption and "label 19" not in caption


def test_labels_long_enough_to_overflow_are_truncated():
    caption = figure_caption([f"a rather wordy label number {i}" for i in range(6)])
    assert len(caption) <= 112
    assert caption.endswith("…")


# ---------------------------------------------------------------- the paths

def test_the_image_path_is_relative_to_the_notes(tmp_path):
    r"""An absolute D:\ path in a .md file breaks the moment the notes are
    opened anywhere else."""
    out = relative_image_path(str(tmp_path / "regions" / "a.png"), tmp_path)
    assert out == "regions/a.png"


def test_a_path_outside_the_notes_folder_stays_absolute(tmp_path):
    other = tmp_path.parent / "elsewhere" / "a.png"
    assert relative_image_path(str(other), tmp_path).endswith("elsewhere/a.png")


def test_identical_crops_score_one(tmp_path):
    from lecturelens.vision.figures import _load_grey

    path = write_crop(tmp_path, "a.png", 180, mark=50)
    grey = _load_grey(str(path))
    assert looks_same(grey, grey) == pytest.approx(1.0)


# ----------------------------------------------------------- the captions

def test_a_stray_glyph_is_not_a_caption():
    """Published under real diagrams as `*>*` and `*F1}, (a), (b)*` - worse
    than no caption, because they look like content and carry none."""
    from lecturelens.vision.figures import is_caption_worthy

    assert not is_caption_worthy(">")
    assert not is_caption_worthy("F1}")
    assert not is_caption_worthy("(a)")
    assert not is_caption_worthy("---")
    assert not is_caption_worthy("")


def test_a_real_word_is_a_caption_even_a_dull_one():
    """`Object` and `Mirror` are short and uninformative, and they are
    genuinely what is written on the diagram. The test is whether the label
    is a word, not whether it is a good one."""
    from lecturelens.vision.figures import is_caption_worthy

    assert is_caption_worthy("Object")
    assert is_caption_worthy("Mirror 1")
    assert is_caption_worthy("Focal length")


def test_junk_labels_are_filtered_out_of_a_mixed_caption():
    from lecturelens.vision.figures import figure_caption

    caption = figure_caption(["F1}", "Object", ">", "Mirror", "(b)"])
    assert "Object" in caption and "Mirror" in caption
    assert "F1}" not in caption and ">" not in caption


def test_a_figure_with_only_junk_labels_falls_back():
    """Better to say where the figure came from than to print a brace."""
    from lecturelens.vision.figures import figure_caption

    caption = figure_caption([">", "(a)", "}"], "Spherical mirrors")
    assert caption == "Figure from the board — Spherical mirrors"
