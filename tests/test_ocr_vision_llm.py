"""Tests for the vision-LLM OCR baseline's guards.

Nothing here loads the model - 2B parameters is not a unit test. What is
tested is the three ways the baseline went wrong when it was first run
against the physics lecture, because each of them silently corrupted the
comparison it exists to provide.
"""

from __future__ import annotations

from lecturelens.experts.ocr_vision_llm import (
    FALLBACK_PROMPTS,
    PROMPT,
    looks_degenerate,
    looks_like_coordinates,
)


# -------------------------------------------------------- grounding mode

def test_a_bounding_box_is_not_a_reading():
    """Asked to "transcribe", Qwen2-VL answers with the box the text is in.
    It did this on 2 of 13 boards even on the plainest wording."""
    assert looks_like_coordinates("(494,478),(792,879)")
    assert looks_like_coordinates("(5,10),(994,989)")
    assert looks_like_coordinates(" (10,10),(990,987) ")


def test_real_text_is_not_mistaken_for_a_box():
    assert not looks_like_coordinates("Types of Images")
    assert not looks_like_coordinates("Focal Length (f): the distance")
    # A board that is genuinely mostly numbers still reads as text.
    assert not looks_like_coordinates("R = 2f so f = R/2")


def test_nothing_is_not_a_box():
    assert not looks_like_coordinates("")
    assert not looks_like_coordinates(None)


# --------------------------------------------------------- decoding loops

def test_a_repetition_loop_is_caught():
    """One board came back as "**Focal length**" forty times - 1844
    characters against a hundred of reference, 1714% CER on its own, which
    made the baseline's mean meaningless."""
    assert looks_degenerate("\n".join(["**Focal length**"] * 20))


def test_a_real_board_is_not_a_loop():
    board = "\n".join([
        "Critical Angle & Total Internal Reflection",
        "Critical angle : The",
        "angle of incidence in",
        "a denser medium for",
        "which the angle of",
        "refraction in rarer",
        "medium becomes 90",
    ])
    assert not looks_degenerate(board)


def test_a_board_that_genuinely_repeats_a_line_survives():
    """Slides do repeat a word. The threshold is far out on purpose."""
    board = "\n".join(["Convex lens", "Focal point", "Focal length",
                       "Focal point", "Object", "Image", "Principal axis"])
    assert not looks_degenerate(board)


def test_a_short_answer_is_never_degenerate():
    assert not looks_degenerate("Image Formed by multiple Mirrors")
    assert not looks_degenerate("")


# -------------------------------------------------------------- prompting

def test_the_prompt_avoids_the_word_that_triggers_grounding():
    """"Transcribe every word of text visible in this lecture slide,
    exactly as written..." returned a bounding box. "Read all the text in
    this image." returned the board. A longer prompt is not a better one."""
    assert "transcribe" not in PROMPT.lower()
    assert len(PROMPT) < 60


def test_there_are_fallbacks_to_try():
    assert FALLBACK_PROMPTS
    assert all("transcribe" not in p.lower() for p in FALLBACK_PROMPTS)
