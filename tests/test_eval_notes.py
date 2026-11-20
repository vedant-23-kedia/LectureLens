"""Tests for the notes-quality checks.

Each check here exists because a person read the Ray Optics notes and named
the fault it counts. The tests are written from the real output, so a check
that passes here is one that would have caught what the review caught.

The precision cases matter as much as the detections. Three of these checks
first shipped with false positives that buried the one finding that mattered -
list markers reported as fabricated figures, an exam hint reported as a
mention of the recording - and a report nobody trusts is a report nobody
reads.
"""

from __future__ import annotations

import json

from lecturelens.evaluation.eval_notes import (
    NotesQuality,
    count_broken_formulas,
    count_junk_captions,
    count_meta_references,
    count_phantom_key_terms,
    count_repeated_figures,
    count_repeated_reference_lines,
    evaluate_notes,
    report,
)


# --------------------------------------------------- formulas on the page

def test_unrenderable_display_math_is_counted():
    r"""What printed "Missing \begin{array}" in the PDF."""
    markdown = (
        "Some notes.\n\n$$\n1{\\cfrac{\\cfrac{1}{-}}1.{\\cfrac{1}{1}}\n$$\n\n"
        "More notes.\n\n$$\nf=\\frac{R}{2}\n$$\n")
    count, examples = count_broken_formulas(markdown)
    assert count == 1
    assert "cfrac" in examples[0]


def test_a_page_of_good_formulas_counts_none():
    markdown = "$$\nf=\\frac{R}{2}\n$$\n\n$$\nm=-\\frac{v}{u}\n$$\n"
    assert count_broken_formulas(markdown)[0] == 0


# ------------------------------------------------------------- figures

def test_a_figure_on_two_pages_is_counted_once_as_a_fault():
    markdown = ("![Ray diagram](regions/board_001_r02.png)\n"
                "![Ray diagram](regions/board_001_r02.png)\n"
                "![Mirror](regions/board_004_r00.png)\n")
    count, names = count_repeated_figures(markdown)
    assert count == 1
    assert names == ["board_001_r02.png"]


def test_distinct_figures_are_not_a_fault():
    markdown = ("![a](regions/one.png)\n![b](regions/two.png)\n")
    assert count_repeated_figures(markdown)[0] == 0


# ------------------------------------------------------------ captions

def test_a_caption_of_ocr_scraps_is_counted():
    """`*>*` and `*F1}, (a), (b)*` appeared under real diagrams."""
    markdown = "![>](a.png)\n![F1}, (a), (b)](b.png)\n![Convex mirror](c.png)\n"
    count, examples = count_junk_captions(markdown)
    assert count == 2
    assert "Convex mirror" not in examples


def test_a_caption_with_one_real_word_among_scraps_is_not_a_fault():
    """Filtering happens in the exporter; a caption that kept a real word did
    its job, and counting it again would report a fault already fixed."""
    assert count_junk_captions("![F1}, Object, (b)](a.png)\n")[0] == 0


# ----------------------------------------------------------- key terms

def test_a_key_term_the_lecture_never_says_is_counted():
    """KeyBERT's stopword step invents bigrams: "refracting surfaces and mu
    is..." yields `surfaces mu`, which was published as a key term."""
    markdown = "**Key terms:** `surfaces mu`, `principal axis`\n"
    source = "those refracting surfaces and mu is relative; the principal axis"
    phantom, total, examples = count_phantom_key_terms(markdown, source)
    assert (phantom, total) == (1, 2)
    assert examples == ["surfaces mu"]


def test_a_single_word_key_term_is_never_phantom():
    markdown = "**Key terms:** `magnification`\n"
    assert count_phantom_key_terms(markdown, "nothing here")[0] == 0


# ------------------------------------------------- mentions of the recording

def test_a_mention_of_the_recording_in_the_notes_is_counted():
    """The notes were asked to read as a student's write-up, not a report on
    a video."""
    markdown = "## A\n\nThe board lists the colonial powers of the period.\n"
    count, found = count_meta_references(markdown)
    assert count == 1
    assert "the board lists" in found


def test_an_exam_hint_may_mention_the_video():
    """Hints are quoted verbatim by design - "see this video again before the
    exam" is the hint, and a paraphrase of it is nothing. Counting it
    reported a fault on a lecture that had none."""
    markdown = ("## Exam hints at a glance\n\n"
                "- `0:00` make sure you see this video again and again\n\n"
                "---\n\n## Section one\n\nA real image forms where rays meet.\n")
    assert count_meta_references(markdown)[0] == 0


def test_the_collapsed_transcript_may_mention_the_recording():
    """It is a verbatim record; "over here" belongs in it."""
    markdown = ("## A\n\nNotes.\n\n<details><summary>Full transcript of this "
                "section</summary>\n\nlike the one shown over here\n\n"
                "</details>\n")
    assert count_meta_references(markdown)[0] == 0


def test_a_cross_reference_line_is_not_a_meta_mention():
    """It quotes the phrase deliberately, to resolve it."""
    markdown = ('## A\n\nNotes.\n\n_"over here" (0:28) refers to the slide '
                'above._\n')
    assert count_meta_references(markdown)[0] == 0


# ------------------------------------------------- cross-reference lines

def test_more_than_two_reference_lines_in_a_section_is_a_fault():
    """Four in a row read as a machine fault, which is how it was reported."""
    lines = "\n".join(
        f'_"over here" ({i}:00) refers to the slide above._' for i in range(4))
    count, _ = count_repeated_reference_lines(f"## A\n\n{lines}\n")
    assert count == 2


def test_two_reference_lines_are_fine():
    lines = "\n".join(
        f'_"over here" ({i}:00) refers to the slide above._' for i in range(2))
    assert count_repeated_reference_lines(f"## A\n\n{lines}\n")[0] == 0


def test_lines_in_different_sections_are_counted_apart():
    line = '_"over here" (0:00) refers to the slide above._'
    markdown = f"## A\n\n{line}\n{line}\n\n## B\n\n{line}\n{line}\n"
    assert count_repeated_reference_lines(markdown)[0] == 0


# ------------------------------------------------------- the whole thing

def test_the_checks_are_recomputed_rather_than_read_from_the_cache(tmp_path):
    """The cache holds what the model produced; the checks live in the code.
    The first version trusted a cached field and went on reporting a false
    positive after it had been fixed.
    """
    folder = tmp_path / "VID"
    folder.mkdir()
    (folder / "notes.json").write_text(json.dumps({"sections": [{
        "index": 0, "summary": "The three rules are 1, 2 and 3.",
        "explained": ["there are rules"],
        "board_text": [],
        # A stale verdict from before the false positive was fixed.
        "meta": {"ungrounded_numbers": ["1", "2", "3"]},
    }]}), encoding="utf-8")
    (folder / "notes.md").write_text("## A\n\nThe three rules.\n",
                                     encoding="utf-8")

    quality = evaluate_notes(folder / "notes.json")
    assert quality.ungrounded_numbers == 0


def test_a_fabricated_year_is_still_caught(tmp_path):
    """The finding the false positives were burying: a lecture about the
    scramble for Africa said "the late 80s and 90s" and the notes said
    1980s and 1990s - a century wrong."""
    folder = tmp_path / "VID"
    folder.mkdir()
    (folder / "notes.json").write_text(json.dumps({"sections": [{
        "index": 0, "summary": "In the late-1980s and 1990s Spain fell.",
        "explained": ["In the late 80s and 90s, after taking control of Spain"],
        "board_text": [], "meta": {},
    }]}), encoding="utf-8")
    (folder / "notes.md").write_text("## A\n\nNotes.\n", encoding="utf-8")

    quality = evaluate_notes(folder / "notes.json")
    assert quality.ungrounded_numbers == 2
    assert "1980" in quality.detail["ungrounded_numbers"]


def test_clean_notes_score_no_faults(tmp_path):
    folder = tmp_path / "VID"
    folder.mkdir()
    (folder / "notes.json").write_text(json.dumps({"sections": [{
        "index": 0, "summary": "A real image forms where the rays converge.",
        "explained": ["a real image is formed when the rays converge"],
        "board_text": [], "meta": {},
    }]}), encoding="utf-8")
    (folder / "notes.md").write_text(
        "## A\n\nA real image forms where the rays converge.\n",
        encoding="utf-8")

    assert evaluate_notes(folder / "notes.json").faults == 0


def test_the_report_says_what_it_is_not():
    """A weighted sum of these counts would look like the review's 6.5/10
    while measuring something much narrower, so the table has to say so."""
    text = report([NotesQuality(video_id="VID", sections=3)])
    assert "not a score" in text
    assert "No faults found" in text


def test_the_report_names_what_is_left():
    quality = NotesQuality(video_id="VID", sections=3, meta_references=2,
                           detail={"meta_references": ["the board lists"]})
    text = report([quality])
    assert "the board lists" in text


def test_the_report_handles_having_nothing_to_score():
    assert "no notes" in report([]).lower()


def test_a_formula_with_words_in_it_is_not_counted_as_broken():
    r"""The column says "will not render", so the test is renderability, not
    trustworthiness. `is_readable_formula` rejects any word inside `\text{}`
    that is not a known quantity name - right for pix2tex output, wrong for
    a formula a model wrote in prose. It counted this one as broken, and it
    renders."""
    from lecturelens.evaluation.eval_notes import count_broken_formulas
    markdown = ("$$\n"
                r"m = -\frac{v}{u} = \frac{\text{height of image}}"
                r"{\text{height of object}}"
                "\n$$\n")
    assert count_broken_formulas(markdown) == (0, [])


def test_unbalanced_braces_are_still_counted():
    r"""The original fault: pix2tex output that printed "Missing
    \begin{array}" where an equation should have been."""
    from lecturelens.evaluation.eval_notes import count_broken_formulas
    count, _ = count_broken_formulas("$$\n" + r"\frac{1}{f" + "\n$$\n")
    assert count == 1


def test_an_invented_command_is_still_counted():
    from lecturelens.evaluation.eval_notes import count_broken_formulas
    count, _ = count_broken_formulas("$$\n" + r"\roulos{x}" + "\n$$\n")
    assert count == 1
