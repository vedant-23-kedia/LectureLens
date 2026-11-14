"""Tests for the OCR evaluation.

These numbers go straight into the report, so the arithmetic is pinned against
cases worked by hand. A silently wrong CER would not look wrong - it would look
like a result.
"""

from __future__ import annotations

import json

import pytest

from lecturelens.evaluation.eval_ocr import (
    error_rates,
    evaluate_ocr,
    normalise,
    report,
)


# ------------------------------------------------------------------ edit rates

def test_identical_text_has_no_error():
    cer, wer = error_rates("the refractive index", "the refractive index")
    assert cer == 0.0 and wer == 0.0


def test_one_wrong_character_in_twenty():
    reference = "abcdefghij"            # 10 characters
    cer, _ = error_rates(reference, "abcdefghiX")
    assert cer == pytest.approx(0.1)


def test_a_deletion_counts():
    cer, _ = error_rates("abcde", "abce")
    assert cer == pytest.approx(0.2)


def test_an_insertion_counts():
    cer, _ = error_rates("abcd", "abcde")
    assert cer == pytest.approx(0.25)


def test_word_error_rate_is_per_word():
    _, wer = error_rates("alpha beta gamma delta", "alpha beta gamma dclta")
    assert wer == pytest.approx(0.25)


def test_scoring_ignores_case():
    """OCR casing is not what is being measured here."""
    _, wer = error_rates("alpha beta gamma delta", "alpha beta gamma DELTA")
    assert wer == 0.0


def test_cer_is_gentler_than_wer_on_short_text():
    """Why CER is the headline number for board text.

    Board text is short and fragmentary: one wrong character in a six-word line
    swings WER by 17% while CER reflects the damage actually done.
    """
    cer, wer = error_rates("one two three four five six", "one two three four five siz")
    assert cer < wer


def test_empty_hypothesis_is_total_error():
    cer, wer = error_rates("something written", "")
    assert cer == pytest.approx(1.0)
    assert wer == pytest.approx(1.0)


def test_empty_reference_does_not_divide_by_zero():
    cer, wer = error_rates("", "hallucinated text")
    assert cer >= 0.0 and wer >= 0.0


def test_normalise_collapses_whitespace_and_case():
    assert normalise("  The   REFRACTIVE\nindex ") == normalise("the refractive index")


# -------------------------------------------------------------- the full score

def _fixture(tmp_path, truth, before, after):
    truth_path = tmp_path / "gold.json"
    truth_path.write_text(json.dumps({
        "video_id": "test",
        "transcriptions": [{"index": 0, "timestamp": 1.0, "text": truth}],
    }), encoding="utf-8")

    reading = {"index": 0, "timestamp": 1.0, "content": after}
    if before != after:
        reading["content_raw"] = before
    readings_path = tmp_path / "ocr_correct.json"
    readings_path.write_text(json.dumps({"readings": [reading]}), encoding="utf-8")
    return truth_path, readings_path


def test_correction_that_helps_is_counted_as_helping(tmp_path):
    truth, readings = _fixture(
        tmp_path, "spherical mirror", "pherical mirror", "spherical mirror"
    )
    score = evaluate_ocr(truth, readings)
    assert score.n == 1
    assert score.cer_after < score.cer_before
    assert score.boards_helped == 1 and score.boards_harmed == 0


def test_correction_that_harms_is_counted_as_harming(tmp_path):
    """A correction that raises CER is worse than none at all.

    It invents content that was never on the board, which an aggregate error
    rate can hide, so it is counted separately.
    """
    truth, readings = _fixture(
        tmp_path, "the image moves toward", "the image moves toward",
        "the image move towards",
    )
    score = evaluate_ocr(truth, readings)
    assert score.boards_harmed == 1
    assert score.cer_after > score.cer_before


def test_an_untouched_board_is_unchanged(tmp_path):
    truth, readings = _fixture(tmp_path, "focal length", "focal length", "focal length")
    score = evaluate_ocr(truth, readings)
    assert score.boards_unchanged == 1
    assert score.cer_delta == pytest.approx(0.0)


def test_missing_content_raw_means_before_equals_after(tmp_path):
    """`content_raw` is only written when correction changed something."""
    truth, readings = _fixture(tmp_path, "focal length", "focal length", "focal length")
    data = json.loads(readings.read_text(encoding="utf-8"))
    assert "content_raw" not in data["readings"][0]
    score = evaluate_ocr(truth, readings)
    assert score.cer_before == score.cer_after


def test_boards_without_a_transcription_are_skipped(tmp_path):
    truth, readings = _fixture(tmp_path, "focal length", "focal length", "focal length")
    data = json.loads(readings.read_text(encoding="utf-8"))
    data["readings"].append({"index": 99, "timestamp": 2.0, "content": "unlabelled"})
    readings.write_text(json.dumps(data), encoding="utf-8")
    assert evaluate_ocr(truth, readings).n == 1


def test_no_overlap_raises_rather_than_reporting_zero(tmp_path):
    """Scoring nothing must not look like scoring perfectly."""
    truth, readings = _fixture(tmp_path, "focal length", "x", "x")
    data = json.loads(readings.read_text(encoding="utf-8"))
    data["readings"][0]["timestamp"] = 900.0      # a different board state
    data["readings"][0]["index"] = 42
    readings.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="no boards"):
        evaluate_ocr(truth, readings)


def test_boards_are_matched_by_timestamp_not_index(tmp_path):
    """Indices shift whenever keyframe selection changes.

    Adding the maximum-gap guarantee took the reference lecture from 17 boards
    to 24, so gold entry 5 became board 6. An index-keyed lookup would then
    score a transcription against a different board while appearing to work.
    """
    truth, readings = _fixture(
        tmp_path, "spherical mirror", "pherical mirror", "spherical mirror"
    )
    data = json.loads(readings.read_text(encoding="utf-8"))
    data["readings"][0]["index"] = 7              # renumbered, same moment
    readings.write_text(json.dumps(data), encoding="utf-8")

    score = evaluate_ocr(truth, readings)
    assert score.n == 1
    assert score.boards_helped == 1


def test_a_small_timestamp_drift_still_matches(tmp_path):
    """Keyframe moments move by a frame interval when sampling changes."""
    truth, readings = _fixture(tmp_path, "focal length", "focal length", "focal length")
    data = json.loads(readings.read_text(encoding="utf-8"))
    data["readings"][0]["timestamp"] = 3.0        # gold says 1.0
    readings.write_text(json.dumps(data), encoding="utf-8")
    assert evaluate_ocr(truth, readings).n == 1


def test_report_mentions_each_board_and_the_verdict(tmp_path):
    truth, readings = _fixture(
        tmp_path, "spherical mirror", "pherical mirror", "spherical mirror"
    )
    text = report(evaluate_ocr(truth, readings))
    assert "helped" in text
    assert "#0" in text
