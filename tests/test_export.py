"""Tests for the Markdown and PDF exporters.

The exporters are the last step, so a fault here throws away everything the
earlier phases got right: equations rendered as raw TeX, images that resolve to
nothing, timestamps that do not link back to the video.
"""

from __future__ import annotations

from pathlib import Path

from lecturelens.export.markdown_export import (
    build_markdown,
    diagram_caption,
    section_markdown,
    write_markdown,
)
from lecturelens.export.pdf_export import markdown_to_html


def notes(**overrides) -> dict:
    base = {
        "index": 0, "start": 65.0, "end": 120.0, "title": None,
        "summary": "A convex lens converges parallel light to a focus.",
        "summariser": "textrank",
        "explained": ["A convex lens converges parallel light to a focus."],
        "board_text": [{"content": "Lens Formula", "confidence": 0.9}],
        "equations": [{"content": r"\frac{1}{f} = \frac{1}{v} - \frac{1}{u}"}],
        "diagrams": [],
        "key_terms": ["convex lens", "focal length"],
        "exam_hints": [],
        "definitions": [],
        "references": [],
        "meta": {},
    }
    base.update(overrides)
    return base


# ------------------------------------------------------------------ markdown

def test_a_timestamp_links_back_into_the_video():
    """The reason the word-level timeline was kept honest through Phase 1-5."""
    out = section_markdown(notes(), "OgbBtDCNELA", include_transcript=False)
    assert "youtube.com/watch?v=OgbBtDCNELA&t=65s" in out
    assert "1:05" in out


def test_a_local_file_gets_a_plain_timestamp_not_a_broken_link():
    out = section_markdown(notes(), None, include_transcript=False)
    assert "youtube.com" not in out
    assert "1:05" in out


def test_equations_are_emitted_as_display_latex():
    """So the PDF renders mathematics instead of transliterating it."""
    out = section_markdown(notes(), None, include_transcript=False)
    assert "$$" in out
    assert r"\frac{1}{f}" in out


def test_pix2tex_style_wrappers_are_stripped():
    out = section_markdown(
        notes(equations=[{"content": r"\scriptstyle{\frac{1}{f}}"}]),
        None, include_transcript=False,
    )
    assert r"\scriptstyle" not in out


def test_an_uncertain_board_reading_is_marked_not_hidden():
    """A hedged line can be judged by the reader; a confident wrong one cannot."""
    out = section_markdown(
        notes(board_text=[{"content": "focal lenght", "uncertain": True}]),
        None, include_transcript=False,
    )
    assert "uncertain" in out.lower()


def test_exam_hints_appear_verbatim():
    hint = "Remember the sign convention."
    out = section_markdown(notes(exam_hints=[hint]), None, include_transcript=False)
    assert hint in out


def test_the_transcript_can_be_left_out():
    with_it = section_markdown(notes(), None, include_transcript=True)
    without = section_markdown(notes(), None, include_transcript=False)
    assert "<details>" in with_it and "<details>" not in without


def test_the_document_has_chapters_and_an_exam_hint_summary():
    doc = build_markdown(
        [notes(exam_hints=["Remember the sign convention."])],
        title="Ray Optics", video_id="abc123",
    )
    assert "## Chapters" in doc
    assert "## Exam hints at a glance" in doc
    assert "Remember the sign convention." in doc


def test_no_exam_hint_section_when_there_are_none():
    doc = build_markdown([notes()], title="Ray Optics", video_id="abc")
    assert "Exam hints at a glance" not in doc


def test_markdown_is_written_to_disk(tmp_path):
    path = write_markdown("# hello\n", tmp_path / "notes.md")
    assert path.exists() and path.read_text(encoding="utf-8").startswith("# hello")


# -------------------------------------------------------------- captions

def test_a_caption_identifies_the_figure_rather_than_repeating_the_board():
    """OCR returns every scrap inside a figure; joining them all is not a caption.

    Unbounded, this produced a seventeen-item caption that repeated the slide
    and carried the presenter's handle.
    """
    caption = diagram_caption([f"label {i}" for i in range(20)])
    assert len(caption) <= 120
    assert caption.count(",") <= 6


def test_a_caption_drops_the_handle():
    caption = diagram_caption(["Object", "Mirror 1", "shreyas_vedantu"])
    assert "shreyas" not in caption
    assert "Object" in caption


def test_a_figure_with_no_readable_labels_still_gets_a_caption():
    assert diagram_caption([]) == "Board diagram"
    assert diagram_caption(["shreyas_vedantu"]) == "Board diagram"


# ------------------------------------------------------------------- html

def test_html_wires_up_mathjax():
    html = markdown_to_html("$$x^2$$", "Test")
    assert "MathJax" in html and "tex-mml-svg" in html


def test_mathjax_renders_to_svg_and_not_to_fonts():
    r"""The SVG build, not CHTML, and the reason is the whole point.

    CHTML sets glyphs in a web font and draws a fraction's bar as a CSS
    border. Printing that through Chromium painted the border and dropped
    the font, so every formula in the exported PDF came out as its fraction
    bars hanging in white space. Measured on the physics lecture: 112 path
    objects in the PDF before, 744 after.
    """
    html = markdown_to_html("$$\\frac{1}{f}$$", "Test")
    assert "tex-mml-chtml" not in html
    # 'local' caches each glyph in <defs> and references it with <use>,
    # which Chromium's print path does not always resolve.
    assert "fontCache: 'none'" in html


def test_both_inline_delimiters_are_configured():
    """`$...$` is what the summariser writes; without it, 66 formulas in one
    lecture printed as raw TeX."""
    html = markdown_to_html("x", "Test")
    assert "inlineMath" in html and "['$', '$']" in html


def test_html_signals_when_typesetting_has_finished():
    """Printing before MathJax finishes captures raw TeX where maths should be."""
    assert "__mathjaxDone" in markdown_to_html("$$x$$", "Test")


def test_image_paths_become_absolute_urls(tmp_path):
    """Chromium renders from a temp file, so relative paths resolve to nothing."""
    image = tmp_path / "board.png"
    image.write_bytes(b"\x89PNG\r\n\x1a\n")
    html = markdown_to_html("![board](board.png)", "Test", base=tmp_path)
    assert "file:///" in html


def test_a_missing_image_is_left_alone(tmp_path):
    html = markdown_to_html("![board](absent.png)", "Test", base=tmp_path)
    assert "absent.png" in html


# --------------------------------------------- what the review of a real
# --------------------------------------------- lecture's notes turned up

def test_unreadable_formulas_do_not_reach_the_page():
    """pix2tex returns LaTeX for any crop, so a diagram comes back as a
    formula with unbalanced braces. Rendered, those printed "Missing
    \begin{array}" in the PDF where an equation should have been."""
    section = notes(equations=[
        {"content": r"1{\cfrac{\cfrac{1}{-}}1.{\cfrac{1}{1}}"},
        {"content": r"\begin{array}{l}{{\mathrm{~[QCD]fiflCQtior]\cdot~}}\end"},
        {"content": r"f=\frac{R}{2}"},
    ])
    out = section_markdown(section, "vid", False)

    assert r"f=\frac{R}{2}" in out
    assert "cfrac" not in out
    assert "QCD" not in out


def test_the_same_figure_is_not_printed_in_two_sections():
    """Boards outnumber sections about five to one and most boards belong to
    two sections, so ten of twenty-three figures appeared twice in one
    lecture's notes."""
    figure = {"path": "regions/board_001_r02.png", "area_fraction": 0.5,
              "content": {"labels": ["Ray diagram"]}}
    shown: set[str] = set()
    first = section_markdown(notes(index=0, diagrams=[figure]), "vid", False,
                             None, shown)
    second = section_markdown(notes(index=1, diagrams=[figure]), "vid", False,
                              None, shown)

    assert "board_001_r02.png" in first
    assert "board_001_r02.png" not in second


def test_without_the_shared_record_a_figure_may_repeat():
    """The de-duplication is the caller's to opt into, so a section rendered
    on its own still shows its own figures."""
    figure = {"path": "regions/board_001_r02.png", "area_fraction": 0.5,
              "content": {"labels": ["Ray diagram"]}}
    one = section_markdown(notes(diagrams=[figure]), "vid", False)
    two = section_markdown(notes(diagrams=[figure]), "vid", False)
    assert "board_001_r02.png" in one and "board_001_r02.png" in two


def test_repeated_mentions_of_one_phrase_become_one_line():
    """Four consecutive lines of `_"over here" ... refers to the printed
    above._` read as a machine fault rather than a cross-reference, and
    "the printed above" is not something a person would write."""
    from lecturelens.export.markdown_export import reference_notes

    links = [
        {"mention": {"text": "over here", "start": 28}, "region_label": "printed"},
        {"mention": {"text": "over here", "start": 36}, "region_label": "printed"},
        {"mention": {"text": "over here", "start": 45}, "region_label": "printed"},
    ]
    lines = reference_notes(links)

    assert len(lines) == 1
    assert "0:28" in lines[0] and "0:36" in lines[0] and "0:45" in lines[0]
    assert "slide above" in lines[0]
    assert "the printed above" not in lines[0]


def test_a_single_mention_reads_as_the_singular():
    from lecturelens.export.markdown_export import reference_notes

    lines = reference_notes([
        {"mention": {"text": "this curve", "start": 56}, "region_label": "diagram"}])
    assert lines == ['_"this curve" (0:56) refers to the diagram above._']


def test_mentions_pointing_at_different_things_stay_apart():
    from lecturelens.export.markdown_export import reference_notes

    lines = reference_notes([
        {"mention": {"text": "over here", "start": 10}, "region_label": "printed"},
        {"mention": {"text": "over here", "start": 20}, "region_label": "diagram"},
    ])
    assert len(lines) == 2


def test_only_a_couple_of_reference_lines_survive_a_section():
    from lecturelens.export.markdown_export import reference_notes

    links = [{"mention": {"text": f"phrase {i}", "start": i},
              "region_label": "printed"} for i in range(10)]
    assert len(reference_notes(links)) <= 2
