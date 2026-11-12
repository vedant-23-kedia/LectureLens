"""Tests for the cleaning stage.

The property that matters most here is that no timestamp is ever invented: a
sentence's start and end must come from words that actually survived into it.
"""

import pytest

from lecturelens.nlp.cleaning import (
    PunctuationResult,
    _split_on_pauses,
    normalize,
    remove_fillers,
    split_sentences,
    to_timed_words,
)
from lecturelens.schema import TimedWord, TranscriptSegment


def words(*specs) -> list[TimedWord]:
    """words(("the", 0.0, 0.2), ...) -> TimedWords."""
    return [TimedWord(text=t, start=s, end=e, exact=True) for t, s, e in specs]


# --------------------------------------------------------------- 1. flattening

def test_caption_chunks_get_proportional_word_times():
    seg = TranscriptSegment(text="a bbbb", start=10.0, end=20.0, source="vtt")
    out = to_timed_words([seg])

    assert [w.text for w in out] == ["a", "bbbb"]
    # 10 seconds split 1:4 by character length -> 2s and 8s
    assert out[0].start == pytest.approx(10.0)
    assert out[0].end == pytest.approx(12.0)
    assert out[1].end == pytest.approx(20.0)
    assert all(not w.exact for w in out), "interpolated times must be marked inexact"


def test_existing_word_timestamps_are_preserved():
    seg = TranscriptSegment(
        text="two x", start=0.0, end=9.0, source="whisper",
        words=words(("two", 1.0, 1.4), ("x", 1.5, 1.8)),
    )
    out = to_timed_words([seg])
    assert [(w.start, w.end) for w in out] == [(1.0, 1.4), (1.5, 1.8)]
    assert all(w.exact for w in out)


def test_word_times_never_run_backwards():
    segs = [
        TranscriptSegment(text="first chunk here", start=0.0, end=3.0, source="vtt"),
        TranscriptSegment(text="second chunk here", start=3.0, end=6.0, source="vtt"),
    ]
    out = to_timed_words(segs)
    for a, b in zip(out, out[1:]):
        assert a.start <= b.start
        assert a.end <= b.end + 1e-6


# ------------------------------------------------------------------ 2. fillers

def test_safe_fillers_are_always_dropped():
    kept, removed = remove_fillers(
        words(("um", 0.0, 0.2), ("the", 0.3, 0.5), ("uh", 0.6, 0.8), ("sum", 0.9, 1.2))
    )
    assert [w.text for w in kept] == ["the", "sum"]
    assert removed == 2


def test_like_survives_as_a_content_word():
    """'collect like terms' must not lose 'like' - it is maths, not a filler."""
    kept, removed = remove_fillers(
        words(("collect", 0.0, 0.4), ("like", 0.4, 0.6), ("terms", 0.6, 1.0))
    )
    assert [w.text for w in kept] == ["collect", "like", "terms"]
    assert removed == 0


def test_like_is_dropped_when_a_pause_marks_it_as_an_aside():
    kept, removed = remove_fillers(
        words(("and", 0.0, 0.3), ("like", 1.2, 1.4), ("we", 1.5, 1.7))
    )
    assert [w.text for w in kept] == ["and", "we"]
    assert removed == 1


def test_multiword_fillers_are_matched_whole():
    kept, _ = remove_fillers(
        words(("you", 2.0, 2.2), ("know", 2.2, 2.4), ("this", 2.5, 2.8)),
        contextual=("you know",),
    )
    assert [w.text for w in kept] == ["this"]


def test_normalize_strips_punctuation_and_case():
    assert normalize("Derivative,") == "derivative"
    assert normalize("don't") == "don't"
    assert normalize("...") == ""


# ------------------------------------------------------------------- 3/4 split

def test_sentence_times_come_from_their_own_words():
    timed = words(
        ("The", 1.0, 1.2), ("sum", 1.2, 1.5), ("converges.", 1.5, 2.0),
        ("Now", 5.0, 5.2), ("differentiate.", 5.2, 6.0),
    )
    result = PunctuationResult(
        words=[w.text for w in timed], times=timed, aligned=True
    )
    sentences = split_sentences(result, spacy_model="en_core_web_sm")

    # spaCy may be unavailable in a bare environment; the fallback still must
    # produce sentences with real word times.
    assert sentences
    assert sentences[0].start == pytest.approx(1.0)
    assert sentences[-1].end == pytest.approx(6.0)
    for s in sentences:
        assert s.end > s.start
    assert [s.index for s in sentences] == list(range(len(sentences)))


def test_pause_fallback_cuts_on_silence():
    timed = words(
        ("one", 0.0, 0.2), ("two", 0.2, 0.4), ("three", 0.4, 0.6), ("four", 0.6, 0.8),
        ("five", 3.0, 3.2), ("six", 3.2, 3.4), ("seven", 3.4, 3.6), ("eight", 3.6, 3.8),
    )
    sentences = _split_on_pauses(timed, pause_seconds=0.45, max_seconds=30.0)
    assert len(sentences) == 2
    assert sentences[0].text == "one two three four"
    assert sentences[1].start == pytest.approx(3.0)


def test_overlong_sentences_are_cut_at_the_biggest_pause():
    # 12 words spanning 60s with one clear 5s pause in the middle.
    specs = [(f"w{i}", float(i), float(i) + 0.3) for i in range(6)]
    specs += [(f"w{i}", float(i) + 20.0, float(i) + 20.3) for i in range(6, 12)]
    timed = words(*specs)
    result = PunctuationResult([w.text for w in timed], timed, aligned=True)

    sentences = split_sentences(
        result, spacy_model="en_core_web_sm", max_sentence_seconds=10.0
    )
    assert len(sentences) >= 2
    assert all(s.duration <= 10.0 or len(s.text.split()) < 8 for s in sentences)


def test_unaligned_punctuation_falls_back_instead_of_guessing():
    timed = words(("a", 0.0, 0.2), ("b", 0.2, 0.4), ("c", 2.0, 2.2), ("d", 2.2, 2.4))
    result = PunctuationResult([w.text for w in timed], timed, aligned=False)
    sentences = split_sentences(result, max_sentence_seconds=30.0)
    assert sentences
    assert all(s.meta.get("split") == "pause" for s in sentences)


def test_empty_input_is_handled():
    assert to_timed_words([]) == []
    assert remove_fillers([]) == ([], 0)
    assert split_sentences(PunctuationResult([], [], aligned=True)) == []
