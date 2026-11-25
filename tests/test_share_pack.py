"""Tests for reading a filled-in answer pack back into the label sheets.

Both of these were real failures on the first pack that came back, and both
were silent: one returned seventeen blank sections out of eighteen while
reporting success, and the other would have marked the OCR down for failing
to read words that were never on the board.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from read_share_pack import parse, strip_scaffolding  # noqa: E402


def pack(sections):
    out = ["ANSWERS", ""]
    for n, (a, b, note) in enumerate(sections, 1):
        out += ["================================================",
                f" SECTION {n} of {len(sections)}",
                "================================================", "",
                "BOX A", "-----", a, "-----", "",
                "BOX B", "-----", b, "-----", "",
                f"NOTE: {note}", ""]
    return "\n".join(out)


# ----------------------------------------------------- reading every section

def test_every_section_is_read_not_just_the_first():
    """`parse` assigned its result to `text`, the name of its own parameter,
    so from the second section on it sliced section one's answer instead of
    the file. Seventeen of eighteen came back blank, and the run reported
    success."""
    text = pack([("seen one", "slide one", ""),
                 ("seen two", "slide two", ""),
                 ("seen three", "slide three", "")])
    answers = parse(text)
    assert len(answers) == 3
    assert answers[2]["text"] == "seen two"
    assert answers[3]["slide_text"] == "slide three"


def test_a_note_is_kept_with_its_section():
    answers = parse(pack([("a", "b", "the bottom line is hidden")]))
    assert answers[1]["note"] == "the bottom line is hidden"


def test_an_empty_section_stays_empty():
    answers = parse(pack([("", "", "")]))
    assert answers[1]["text"] == "" and answers[1]["slide_text"] == ""


# --------------------------------------------- the typist's own headings

def test_organising_headings_are_removed():
    """Not on the board. A reference containing them marks the reader down
    for failing to read words that were never there."""
    for heading in ("Bottom text:", "Words visible in the picture:",
                    "Words written on the map:", "Words written on the gears:",
                    "Text shown in the picture:"):
        kept, dropped = strip_scaffolding(heading + "\nCORN LAWS")
        assert dropped == 1, heading
        assert kept == "CORN LAWS"


def test_board_text_that_merely_resembles_a_heading_survives():
    """The pattern matches a whole line ending in a colon, so a real board
    heading carrying one of those words is kept."""
    board = "In a Nutshell:\nThe Silk Routes were crucial trade links"
    kept, dropped = strip_scaffolding(board)
    assert dropped == 0
    assert kept == board

    board2 = "Words written by the lecturer are shown below in red"
    assert strip_scaffolding(board2) == (board2, 0)


def test_bullets_are_left_alone():
    """Some boards really do use bullets, and telling the typist's from the
    board's is guesswork from the text alone."""
    board = "- Britain\n- OPIUM DEFICIT\n- China"
    assert strip_scaffolding(board) == (board, 0)


def test_the_count_comes_back_with_the_text():
    text = pack([("Bottom text:\nreal", "Words written on the map:\nreal", "")])
    assert parse(text)[1]["scaffolding_removed"] == 2


def test_nothing_to_strip_is_not_an_error():
    assert strip_scaffolding("") == ("", 0)
    assert strip_scaffolding(None) == ("", 0)
