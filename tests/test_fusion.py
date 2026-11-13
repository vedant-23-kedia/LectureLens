"""Tests for the alignment and the confidence-weighted merge.

Alignment decides which board belongs to which part of the lecture, and the
merge decides how far to trust what was read off it. Both are easy to get
subtly wrong in ways that look fine: a board attached to the section after the
one it belongs to still produces notes, just notes with the diagram under the
wrong heading.
"""

from __future__ import annotations

import json

import pytest

from lecturelens.fusion.aligner import align, coverage, overlap
from lecturelens.fusion.fusion import (
    fuse,
    merge_board_item,
    spoken_vocabulary,
    transcript_support,
)


def section(index, start, end, sentences=None):
    return {"index": index, "start": start, "end": end,
            "sentences": sentences or []}


def region(order=0, label="printed", content="refraction of light",
           confidence=0.9, area=0.3):
    return {"order": order, "used_label": label, "content": content,
            "confidence": confidence, "area_fraction": area,
            "path": f"r{order}.png"}


def board(index, timestamp, regions=None):
    return {"index": index, "timestamp": timestamp,
            "regions": regions if regions is not None else [region()]}


def spoken(text, start, end, **extra):
    return {"index": extra.pop("index", 0), "text": text,
            "start": start, "end": end, **extra}


# ------------------------------------------------------------------- overlap

def test_overlap_of_disjoint_intervals_is_zero():
    assert overlap(0, 10, 20, 30) == 0


def test_overlap_is_the_shared_seconds():
    assert overlap(0, 10, 5, 30) == 5


# ----------------------------------------------------------------- alignment

def test_a_board_joins_the_section_its_span_overlaps():
    sections = [section(0, 0, 100), section(1, 100, 200)]
    # Keyframe at 150 with a 60s lookback: the board was being written from
    # 90s, which is inside section 0, so it legitimately touches both.
    result = align(sections, [board(0, 150)], tolerance=0, max_lookback=60)
    assert {a.section_index for a in result.attachments} == {0, 1}
    dominant = [a for a in result.attachments if a.dominant]
    assert [a.section_index for a in dominant] == [1]


def test_a_board_outside_its_lookback_does_not_reach_back():
    sections = [section(0, 0, 100), section(1, 100, 200)]
    result = align(sections, [board(0, 190)], tolerance=0, max_lookback=60)
    assert {a.section_index for a in result.attachments} == {1}


def test_a_board_is_placed_by_its_span_not_its_timestamp():
    """A keyframe is the END of its state, so content accrued before it.

    Placing a board by its timestamp alone puts a derivation written across a
    boundary entirely in the section that happened to contain its last moment.
    """
    sections = [section(0, 0, 100), section(1, 100, 200)]
    # One board, keyframe at 110: its span starts at 0, so it covers both.
    result = align(sections, [board(0, 110)], tolerance=0)
    assert {a.section_index for a in result.attachments} == {0, 1}


def test_the_dominant_section_is_the_one_it_overlaps_most():
    sections = [section(0, 0, 90), section(1, 90, 100)]
    result = align(sections, [board(0, 100)], tolerance=0)
    dominant = [a for a in result.attachments if a.dominant]
    assert len(dominant) == 1
    assert dominant[0].section_index == 0


def test_tolerance_reaches_across_a_boundary():
    sections = [section(0, 0, 100), section(1, 100, 200)]
    tight = align(sections, [board(0, 99)], tolerance=0)
    loose = align(sections, [board(0, 99)], tolerance=20)
    assert {a.section_index for a in tight.attachments} == {0}
    assert {a.section_index for a in loose.attachments} == {0, 1}


def test_an_unattached_board_is_reported():
    result = align([section(0, 0, 10)], [board(0, 500)], tolerance=0)
    assert result.unattached_boards == [0]


def test_sections_without_a_board_are_reported():
    result = align([section(0, 0, 10), section(9, 900, 999)],
                   [board(0, 5)], tolerance=0)
    assert 9 in result.empty_sections


def test_coverage_counts_both_directions():
    sections = [section(0, 0, 100), section(1, 100, 200)]
    result = align(sections, [board(0, 50)], tolerance=0)
    stats = coverage(result, sections, [board(0, 50)])
    assert stats["boards"] == 1 and stats["sections"] == 2
    assert stats["board_coverage"] == 1.0
    assert stats["section_coverage"] == 0.5


def test_alignment_is_json_friendly():
    result = align([section(0, 0, 100)], [board(0, 50)])
    json.dumps(result.to_dict())


# ------------------------------------------------------------------- support

def test_spoken_vocabulary_is_windowed():
    sentences = [spoken("refraction bends the ray", 0, 10),
                 spoken("diffraction gratings later", 500, 510)]
    words = spoken_vocabulary(sentences, 5, 5, window=60)
    assert "refraction" in words and "diffraction" not in words


def test_transcript_support_is_the_corroborated_share():
    assert transcript_support("refraction of light", {"refraction", "light"}) == 1.0
    assert transcript_support("refraction of zzz", {"refraction"}) == pytest.approx(0.5)


def test_support_of_non_text_is_zero():
    assert transcript_support("", {"a"}) == 0.0
    assert transcript_support({"image": "x.png"}, {"a"}) == 0.0


# --------------------------------------------------------------------- trust

def test_a_confident_reading_is_trusted():
    item = merge_board_item(region(confidence=0.9), board(0, 10), [], 0.45, 60, 0.4)
    assert item.trust == "board"


def test_a_weak_reading_the_lecturer_corroborates_is_trusted():
    """Confidence is not the only evidence; the second modality is the point."""
    sentences = [spoken("the refraction of light bends it", 0, 20)]
    item = merge_board_item(
        region(confidence=0.1, content="refraction of light"),
        board(0, 10), sentences, 0.45, 60, 0.4,
    )
    assert item.trust == "board"
    assert item.transcript_support == 1.0


def test_a_weak_uncorroborated_reading_needs_the_transcript():
    item = merge_board_item(
        region(confidence=0.1, content="qqqq wwww eeee"),
        board(0, 10), [spoken("something else entirely", 0, 20)], 0.45, 60, 0.4,
    )
    assert item.trust == "needs_transcript"
    assert "corroborated" in item.reason


def test_equations_are_not_scored_for_transcript_support():
    """Nobody reads LaTeX aloud, so a zero would mean the wrong thing."""
    item = merge_board_item(
        region(label="equation", content=r"\frac{1}{f}", confidence=0.9),
        board(0, 10), [spoken("one by f equals", 0, 20)], 0.45, 60, 0.4,
    )
    assert item.transcript_support == 0.0
    assert item.trust == "board"


# ---------------------------------------------------------------------- fuse

class _Alignment:
    def __init__(self, attachments):
        self._attachments = attachments

    def for_section(self, index):
        return [a for a in self._attachments if a.section_index == index]


def test_fuse_puts_both_modalities_in_one_structure():
    sections = [section(0, 0, 100, [spoken("the ray bends", 0, 5, label="explanation")])]
    boards = [board(0, 50)]
    alignment = align(sections, boards, tolerance=0)
    fused = fuse(sections, boards, [spoken("the ray bends", 0, 5, label="explanation")],
                 alignment, [])
    assert len(fused) == 1
    assert fused[0].sentences and fused[0].board_items
    assert fused[0].stats["board_items"] == 1


def test_off_topic_sentences_are_counted_not_dropped():
    sentences = [spoken("subscribe now", 0, 5, label="off_topic", off_topic=True)]
    sections = [section(0, 0, 100, sentences)]
    fused = fuse(sections, [], sentences, align(sections, [], 0), [])
    assert fused[0].stats["off_topic_sentences"] == 1
    assert len(fused[0].sentences) == 1, "nothing is discarded here"


def test_a_board_barely_overlapping_a_section_is_not_duplicated_into_it():
    """Otherwise the same diagram appears under three headings."""
    sections = [section(0, 0, 99), section(1, 99, 100)]
    boards = [board(0, 100)]
    alignment = align(sections, boards, tolerance=0)
    fused = fuse(sections, boards, [], alignment, [], min_overlap_fraction=0.25)
    assert fused[0].stats["board_items"] == 1      # dominant
    assert fused[1].stats["board_items"] == 0      # 1% overlap, dropped


def test_fused_sections_are_json_friendly():
    sections = [section(0, 0, 100, [spoken("hi", 0, 1)])]
    boards = [board(0, 50)]
    fused = fuse(sections, boards, [spoken("hi", 0, 1)],
                 align(sections, boards, 0), [])
    json.dumps([s.to_dict() for s in fused])
