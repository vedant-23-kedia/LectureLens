"""Tests for topic segmentation.

The maths (coherence curve, smoothing, depth scoring, boundary selection) is
tested on synthetic embeddings so it runs without downloading a model. The
embedding step itself is exercised in the end-to-end run.
"""

import numpy as np
import pytest

from lecturelens.nlp.segmentation import (
    build_sections,
    choose_boundaries,
    coherence_curve,
    depth_scores,
    smooth,
)
from lecturelens.schema import Sentence


def two_topic_embeddings(n_each: int = 6, dim: int = 8) -> np.ndarray:
    """Two orthogonal topics back to back - one obvious boundary in the middle."""
    a = np.zeros((n_each, dim), dtype=np.float32)
    a[:, 0] = 1.0
    b = np.zeros((n_each, dim), dtype=np.float32)
    b[:, 1] = 1.0
    return np.vstack([a, b])


def sentences_at(times: list[tuple[float, float]]) -> list[Sentence]:
    return [
        Sentence(text=f"sentence {i}", start=s, end=e, index=i)
        for i, (s, e) in enumerate(times)
    ]


def evenly_spaced(n: int, seconds: float = 20.0) -> list[Sentence]:
    return sentences_at([(i * seconds, (i + 1) * seconds) for i in range(n)])


# ------------------------------------------------------------- coherence curve

def test_curve_length_is_one_less_than_sentences():
    assert len(coherence_curve(two_topic_embeddings(5), window=2)) == 9


def test_curve_dips_at_the_real_boundary():
    curve = coherence_curve(two_topic_embeddings(6), window=3)
    # Gap 5 is between the last topic-A and the first topic-B sentence.
    assert int(np.argmin(curve)) == 5
    assert curve[5] < 0.2
    assert curve[1] > 0.9, "within a topic, similarity should stay high"


def test_curve_handles_degenerate_input():
    assert len(coherence_curve(np.zeros((1, 4), dtype=np.float32))) == 0
    assert len(coherence_curve(np.zeros((0, 4), dtype=np.float32))) == 0


# -------------------------------------------------------------------- smoothing

def test_smoothing_preserves_length_and_does_not_droop_at_the_edges():
    curve = np.ones(10, dtype=np.float32)
    out = smooth(curve, width=2)
    assert len(out) == len(curve)
    assert out == pytest.approx(np.ones(10), abs=1e-5), (
        "edge padding must not pull a flat curve down at its ends"
    )


def test_smoothing_suppresses_a_single_gap_dip():
    curve = np.full(11, 0.9, dtype=np.float32)
    curve[5] = 0.1          # one-sentence aside, not a topic change
    out = smooth(curve, width=2)
    assert out[5] > curve[5] + 0.3


# ------------------------------------------------------------------- depth

def test_depth_is_zero_on_a_flat_curve():
    assert depth_scores(np.full(8, 0.7, dtype=np.float32)).max() == pytest.approx(0.0)


def test_depth_peaks_at_the_valley():
    curve = np.array([0.9, 0.8, 0.3, 0.8, 0.9], dtype=np.float32)
    depths = depth_scores(curve)
    assert int(np.argmax(depths)) == 2
    # climbs 0.6 on the left and 0.6 on the right
    assert depths[2] == pytest.approx(1.2, abs=1e-5)


def test_a_shallow_dip_scores_below_a_deep_one():
    shallow = depth_scores(np.array([0.9, 0.85, 0.9], dtype=np.float32))[1]
    deep = depth_scores(np.array([0.9, 0.2, 0.9], dtype=np.float32))[1]
    assert shallow < deep


# -------------------------------------------------------- boundary selection

def test_min_section_length_is_respected():
    sentences = evenly_spaced(10, seconds=10.0)   # 10s each, 100s total
    depths = np.full(9, 1.0, dtype=np.float32)    # every gap looks like a boundary
    boundaries = choose_boundaries(
        sentences, depths,
        depth_threshold=0.2, min_section_seconds=45, max_section_seconds=600,
    )
    edges = sorted({0, *boundaries, len(sentences)})
    for start, end in zip(edges, edges[1:]):
        duration = sentences[end - 1].end - sentences[start].start
        assert duration >= 45


def test_overlong_sections_are_split_even_without_a_strong_boundary():
    sentences = evenly_spaced(20, seconds=30.0)      # 600s total
    depths = np.zeros(19, dtype=np.float32)          # no boundary looks good
    depths[9] = 0.05                                 # one faint valley
    boundaries = choose_boundaries(
        sentences, depths,
        depth_threshold=0.5, min_section_seconds=60, max_section_seconds=300,
    )
    assert boundaries, "a 10-minute section must be split regardless of depth"
    edges = sorted({0, *boundaries, len(sentences)})
    for start, end in zip(edges, edges[1:]):
        assert sentences[end - 1].end - sentences[start].start <= 300


def test_no_boundaries_yields_one_section():
    sentences = evenly_spaced(5)
    sections = build_sections(sentences, [])
    assert len(sections) == 1
    assert sections[0].start == sentences[0].start
    assert sections[0].end == sentences[-1].end


def test_sections_tile_the_lecture_without_gaps_or_overlap():
    sentences = evenly_spaced(12, seconds=15.0)
    sections = build_sections(sentences, [4, 8])

    assert [len(s.sentences) for s in sections] == [4, 4, 4]
    assert [s.index for s in sections] == [0, 1, 2]
    # every sentence appears exactly once, in order
    rejoined = [s for section in sections for s in section.sentences]
    assert [s.index for s in rejoined] == list(range(12))
    for earlier, later in zip(sections, sections[1:]):
        assert earlier.end <= later.start


def test_section_text_and_timestamp_helpers():
    sections = build_sections(sentences_at([(0.0, 5.0), (5.0, 65.0)]), [])
    assert sections[0].text == "sentence 0 sentence 1"
    assert sections[0].timestamp == "0:00"
    assert sections[0].duration == pytest.approx(65.0)
