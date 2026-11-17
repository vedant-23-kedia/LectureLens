"""Tests for the notes expert.

Most of these pin behaviour that only became visible by *reading the output*.
Phases 1 to 5 were measured with numbers; notes are the first artefact a person
reads, and reading one exposed four faults that every metric had passed over:
a summary the length of its source, an intro published as an exam hint, OCR
fragments presented as board content, and the presenter's handle on every
section.
"""

from __future__ import annotations

import pytest

from lecturelens.experts.notes import (
    NotesExpert,
    find_boilerplate,
    is_attribution,
    strip_attribution,
    summary_length,
    summarise_textrank,
)


def sentence(text, label="explanation", off_topic=False, exam_hint=False,
             ambiguous=False, index=0):
    return {"index": index, "text": text, "start": float(index),
            "end": float(index + 1), "label": label, "off_topic": off_topic,
            "exam_hint": exam_hint, "ambiguous": ambiguous, "confidence": 0.9}


def board(content, label="printed", confidence=0.9, board_index=0, order=0):
    return {"content": content, "label": label, "confidence": confidence,
            "board_index": board_index, "region_order": order,
            "area_fraction": 0.2, "timestamp": 10.0, "trust": "board",
            "transcript_support": 0.5, "path": "r.png", "reason": ""}


def section(sentences=None, board_items=None, index=0):
    return {"index": index, "start": 0.0, "end": 60.0, "title": None,
            "sentences": sentences or [], "board_items": board_items or [],
            "references": [], "stats": {}}


# ------------------------------------------------------------ summary length

def test_a_summary_is_shorter_than_its_source():
    """The fault that made the first notes a re-ordered transcript.

    `max_summary_sentences: 6` applied to a seven-sentence section returned
    the section. Length has to scale with the source, with the config as a
    ceiling.
    """
    text = " ".join(f"Sentence number {i} says something." for i in range(9))
    assert summary_length(text, cap=6) < 9


def test_the_configured_cap_is_still_a_ceiling():
    text = " ".join(f"Sentence {i}." for i in range(100))
    assert summary_length(text, cap=4) == 4


def test_a_single_sentence_stays_one_sentence():
    assert summary_length("Only one sentence here.", cap=6) == 1


def test_textrank_keeps_the_lecturer_s_own_words():
    """Extractive by construction: it cannot invent a claim."""
    text = ("The refractive index is the ratio of the sines. "
            "A convex lens converges parallel light to a focus. "
            "The image is inverted and real.")
    summary = summarise_textrank(text, 1)
    assert summary
    assert summary.strip() in text


def test_summarising_nothing_returns_nothing():
    assert summarise_textrank("", 3) == ""


# ------------------------------------------------------------- attribution

@pytest.mark.parametrize("text", [
    "shreyas_vedantu", "shreyas_ved", "@shreyas",
    "http://ilectureonline.com", "www.vedantu.com",
])
def test_handles_and_sites_are_attribution(text):
    """A watermark burned into the slide is not something taught.

    Recurrence alone will not catch these: OCR reads the same watermark
    differently on each frame, which splits the count, and gap-filled
    keyframes capture the same slide repeatedly so genuine content recurs too.
    """
    assert is_attribution(text)


@pytest.mark.parametrize("text", [
    "Normal", "Refraction", "The image is same size as the object",
    "Lens Maker's formula", "F",
])
def test_real_board_text_is_not_attribution(text):
    assert not is_attribution(text)


def test_attribution_lines_are_stripped_not_the_whole_block():
    """The watermark sits in the corner of a slide that is real content.

    Discarding the block to lose the handle loses the slide with it.
    """
    cleaned = strip_attribution(
        "Critical Angle & Total Internal Reflection\n"
        "light bends away from the normal\n"
        "shreyas_vedantu"
    )
    assert "Critical Angle" in cleaned
    assert "shreyas" not in cleaned


# -------------------------------------------------------------- board text

def test_ocr_fragments_are_not_published_as_board_content():
    """"C", "2 2 0 0", "il" are noise that looks like content."""
    expert = NotesExpert()
    assert not expert.is_readable("C")
    assert not expert.is_readable("2 2")
    assert expert.is_readable("The image is same size as the object")


def test_board_text_excludes_the_handle(tmp_path):
    expert = NotesExpert()
    text, _, _ = expert.board_pieces(section(board_items=[
        board("Curved Mirror\nshreyas_vedantu"),
    ]))
    assert text and "shreyas" not in str(text[0]["content"])
    assert "Curved Mirror" in str(text[0]["content"])


def test_equations_and_diagrams_are_kept_apart_from_text():
    expert = NotesExpert()
    text, equations, diagrams = expert.board_pieces(section(board_items=[
        board("Lens Formula and Magnification"),
        board(r"\frac{1}{f} = \frac{1}{v} - \frac{1}{u}", label="equation"),
        board({"image": "x.png", "labels": ["Object"]}, label="diagram"),
    ]))
    assert len(text) == 1 and len(equations) == 1 and len(diagrams) == 1


def test_boilerplate_is_found_across_the_lecture_not_one_section():
    sections = [
        section(board_items=[board("Heading one\nWATERMARK", board_index=i)], index=i)
        for i in range(5)
    ]
    assert "watermark" in find_boilerplate(sections, min_share=0.4)


def test_a_line_written_once_is_not_boilerplate():
    sections = [
        section(board_items=[board(f"Unique heading {i}", board_index=i)], index=i)
        for i in range(5)
    ]
    assert find_boilerplate(sections, min_share=0.4) == frozenset()


# ------------------------------------------------------------- the section

def test_off_topic_speech_is_not_summarised():
    """The whole point of the Phase 4 router reaching Phase 6."""
    expert = NotesExpert()
    spoken = expert.spoken_text(section(sentences=[
        sentence("Subscribe to the channel.", label="off_topic", off_topic=True),
        sentence("A convex lens converges light.", index=1),
    ]))
    assert "Subscribe" not in spoken
    assert "convex lens" in spoken


def test_only_confident_exam_hints_are_surfaced():
    """A highlights list is worth less than nothing if it carries junk.

    "Now let's discuss the properties of a plane mirror" was published as an
    exam hint at 0.31 confidence - a discourse transition, not a hint.
    """
    expert = NotesExpert()
    notes = expert.process(section(sentences=[
        sentence("Remember the sign convention.", label="exam_hint", exam_hint=True),
        sentence("Now let's discuss plane mirrors.", label="exam_hint",
                 exam_hint=True, ambiguous=True, index=1),
    ])).content
    assert notes["exam_hints"] == ["Remember the sign convention."]


def test_exam_hints_are_quoted_verbatim():
    """A hint paraphrased is a hint lost."""
    hint = "Remember this, it is frequently asked in boards."
    expert = NotesExpert()
    notes = expert.process(section(sentences=[
        sentence(hint, label="exam_hint", exam_hint=True)
    ])).content
    assert notes["exam_hints"] == [hint]


def test_the_summariser_actually_used_is_reported():
    """`llm` without a key falls back; saying so is the difference between a
    reported method and a true one."""
    expert = NotesExpert(summariser="llm", config=None)
    notes = expert.process(section(sentences=[
        sentence("A convex lens converges parallel light to a point.")
    ])).content
    assert notes["summariser"] == "textrank"


def test_an_empty_section_does_not_crash():
    notes = NotesExpert().process(section()).content
    assert notes["summary"] == ""
    assert notes["exam_hints"] == []


# ------------------------------------------------- boilerplate, line by line

def test_a_watermark_inside_a_multi_line_block_is_removed():
    """The bug this fixes.

    find_boilerplate works per line, because a line is the unit a watermark
    occupies. A board region is usually several lines at once, so testing the
    whole block against a set of single lines never matched - and "GB /
    GRADEBOOSTER" reached the notes three times on the first page of a real
    lecture.
    """
    from lecturelens.experts.notes import NotesExpert

    expert = NotesExpert(boilerplate=frozenset({"gb", "gradebooster"}))
    block = "The Making of a Global World\nGB\nGRADEBOOSTER\n1. The Premodern World"
    assert expert.strip_boilerplate(block) == (
        "The Making of a Global World\n1. The Premodern World")


def test_the_real_lines_around_a_watermark_survive():
    """Dropping the whole block to remove its watermark would cost the
    content that made it worth keeping."""
    from lecturelens.experts.notes import NotesExpert

    expert = NotesExpert(boilerplate=frozenset({"gradebooster"}))
    kept = expert.strip_boilerplate("Silk Routes\nGRADEBOOSTER\nlink the world")
    assert "Silk Routes" in kept and "link the world" in kept
    assert "GRADEBOOSTER" not in kept


def test_a_block_that_is_only_boilerplate_is_not_readable():
    from lecturelens.experts.notes import NotesExpert

    expert = NotesExpert(boilerplate=frozenset({"gb", "gradebooster"}))
    assert expert.is_readable("GB\nGRADEBOOSTER") is False


def test_board_pieces_strips_the_watermark_from_the_content_it_keeps():
    """Not only from the decision to keep it: a block kept for its real lines
    would otherwise still carry the watermark into the notes."""
    from lecturelens.experts.notes import NotesExpert

    expert = NotesExpert(boilerplate=frozenset({"gradebooster"}))
    section = {"board_items": [{
        "label": "printed",
        "content": "Silk Routes link the world\nGRADEBOOSTER",
        "confidence": 0.9,
    }]}
    text, _equations, _diagrams = expert.board_pieces(section)
    assert len(text) == 1
    assert "GRADEBOOSTER" not in text[0]["content"]
    assert "Silk Routes" in text[0]["content"]


def test_content_without_boilerplate_is_unchanged():
    from lecturelens.experts.notes import NotesExpert

    expert = NotesExpert(boilerplate=frozenset({"gradebooster"}))
    text = "A convex lens converges light\nf = R/2"
    assert expert.strip_boilerplate(text) == text
