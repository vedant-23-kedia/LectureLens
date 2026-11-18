"""Tests for the summary evaluation.

The guard that matters most here is the one refusing a reference that is not
marked human-written. Scoring the system against its own notes is the single
easiest way to produce a number that looks like evidence and is not, and the
cache is full of notes.json files with exactly the right shape to do it by
accident.
"""

from __future__ import annotations

import json

import pytest

from lecturelens.evaluation.eval_summary import (
    ROUGE_TYPES,
    SummaryScore,
    evaluate_summary,
    load_reference,
    pair_up,
    report,
    score_control,
    score_rouge,
)


def write(path, payload):
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


# -------------------------------------------------------------- the guard

def test_a_reference_must_say_a_person_wrote_it(tmp_path):
    path = write(tmp_path / "ref.json",
                 {"sections": {"0": "light bends at a boundary"}})
    with pytest.raises(ValueError, match="human_written"):
        load_reference(path)


def test_the_error_explains_why_rather_than_just_refusing(tmp_path):
    """Someone hitting this needs to know it is not a formatting nit."""
    path = write(tmp_path / "ref.json", {"sections": {"0": "x"}})
    with pytest.raises(ValueError) as caught:
        load_reference(path)
    assert "self-consistency" in str(caught.value)


def test_a_human_written_reference_loads(tmp_path):
    path = write(tmp_path / "ref.json",
                 {"human_written": True, "sections": {"0": "light bends"}})
    assert load_reference(path)["sections"]["0"] == "light bends"


def test_an_empty_reference_is_refused(tmp_path):
    path = write(tmp_path / "ref.json", {"human_written": True, "sections": {}})
    with pytest.raises(ValueError, match="no sections"):
        load_reference(path)


# ------------------------------------------------------------- the pairing

def test_one_reference_per_section_pairs_directly():
    reference = {"sections": {"0": "a convex lens converges light"}}
    notes = {"sections": [{"index": 0, "summary": "convex lenses converge"}]}
    pairs = pair_up(reference, notes)
    assert pairs == [("0", "a convex lens converges light",
                      "convex lenses converge")]


def test_a_coarse_reference_joins_the_sections_it_covers():
    """Handwritten notes come in chapter-parts, not per-section, so a part
    naming several sections has to be scored against all of them together."""
    reference = {"sections": {
        "silk routes": {"text": "trade linked Asia and Europe",
                        "sections": [2, 3, 4]},
    }}
    notes = {"sections": [
        {"index": 2, "summary": "first"},
        {"index": 3, "summary": "second"},
        {"index": 4, "summary": "third"},
        {"index": 5, "summary": "not this one"},
    ]}
    pairs = pair_up(reference, notes)
    assert len(pairs) == 1
    assert pairs[0][2] == "first second third"


def test_a_reference_part_with_no_generated_text_is_dropped():
    """Scoring an empty candidate would record a zero for a section the
    summariser was never asked about."""
    reference = {"sections": {"9": "a part the lecture never reached"}}
    notes = {"sections": [{"index": 0, "summary": "something else"}]}
    assert pair_up(reference, notes) == []


def test_a_section_with_an_empty_summary_is_dropped():
    reference = {"sections": {"0": "reference text"}}
    notes = {"sections": [{"index": 0, "summary": "   "}]}
    assert pair_up(reference, notes) == []


# -------------------------------------------------------------- the scoring

def test_identical_text_scores_one():
    pairs = [("0", "a convex lens converges parallel rays",
              "a convex lens converges parallel rays")]
    rouge, per_pair = score_rouge(pairs)
    assert rouge["rouge1"] == pytest.approx(1.0)
    assert per_pair[0]["part"] == "0"


def test_unrelated_text_scores_near_zero():
    pairs = [("0", "a convex lens converges parallel rays",
              "the treaty was signed in vienna")]
    rouge, _ = score_rouge(pairs)
    assert rouge["rouge1"] < 0.2


def test_the_same_content_in_other_words_scores_poorly_on_rouge():
    """Pins the caveat the report has to carry: ROUGE measures wording, and a
    correct summary written differently is punished for it. This is why
    BERTScore leads and why terse handwritten references score low."""
    pairs = [("0", "convex lens -> converges rays -> focal point",
              "A convex lens brings parallel light together at its focus.")]
    rouge, _ = score_rouge(pairs)
    assert rouge["rouge1"] < 0.5, "if this rises, revisit the caveat"


def test_every_rouge_variant_is_reported():
    rouge, _ = score_rouge([("0", "light bends", "light bends")])
    assert set(rouge) == set(ROUGE_TYPES)


# --------------------------------------------------------------- end to end

def test_evaluate_summary_runs_without_bertscore(tmp_path):
    """BERTScore downloads a model, so the fast path has to work without it."""
    reference = write(tmp_path / "ref.json", {
        "human_written": True,
        "sections": {"0": "a convex lens converges parallel rays to a focus"},
    })
    notes = write(tmp_path / "notes.json", {"sections": [
        {"index": 0, "summary": "a convex lens converges parallel rays"},
    ]})
    score = evaluate_summary(reference, notes, summariser="textrank",
                             skip_bertscore=True)
    assert score.pairs == 1
    assert score.rouge["rouge1"] > 0.7
    assert score.bertscore == {}


def test_evaluate_summary_refuses_generated_references(tmp_path):
    """The realistic accident: pointing it at a cached notes.json."""
    reference = write(tmp_path / "notes.json",
                      {"sections": [{"index": 0, "summary": "generated"}]})
    notes = write(tmp_path / "other.json",
                  {"sections": [{"index": 0, "summary": "generated"}]})
    with pytest.raises(ValueError, match="human_written"):
        evaluate_summary(reference, notes, skip_bertscore=True)


def test_the_report_names_the_rouge_caveat():
    """A number quoted without it invites the wrong conclusion."""
    score = SummaryScore(summariser="textrank", pairs=4,
                         rouge={n: 0.3 for n in ROUGE_TYPES},
                         bertscore={"f1": 0.86})
    text = report([score])
    assert "textrank" in text
    assert "BERTScore" in text
    assert "n-gram" in text or "wording" in text


def test_the_report_handles_having_nothing_to_say():
    assert "no scores" in report([])


# ----------------------------------------------------------- the controls

def test_a_control_scores_the_reference_against_another_lecture(tmp_path):
    """The headline is unreadable without it.

    Unrescaled BERTScore is cosine similarity between contextual embeddings,
    and any two pieces of fluent English share a lot of that, so the floor is
    high rather than zero. On the real data the reference scored 83.7%
    against its own lecture's notes and 81.2% against a lecture about a
    different subject - 2.5 points apart. ROUGE-1 separated the same pair by
    16 points. Quoting the BERTScore alone would claim a result the
    measurement does not support.
    """
    reference = {
        "human_written": True,
        "sections": {"silk routes": {
            "text": "Silk and pottery travelled west while gold and silver "
                    "flowed east along the silk routes.",
            "sections": [0]}},
    }
    other = write(tmp_path / "other.json", {"sections": [
        {"index": 0, "summary": "A pendulum's period depends on its length "
                                "and the acceleration due to gravity."}]})
    rows = score_control(reference, [other], skip_bertscore=True)

    assert len(rows) == 1
    assert rows[0]["control"] == tmp_path.name
    assert rows[0]["pairs"] == 1
    assert rows[0]["rouge"]["rouge1"] < 0.2


def test_a_control_that_lines_up_with_nothing_is_left_out(tmp_path):
    """A lecture whose sections the reference never names says nothing about
    the floor, and a row of zeroes would read as a strong result."""
    reference = {"human_written": True,
                 "sections": {"intro": {"text": "Globalisation.",
                                        "sections": [7]}}}
    other = write(tmp_path / "other.json",
                  {"sections": [{"index": 0, "summary": "Unrelated."}]})
    assert score_control(reference, [other], skip_bertscore=True) == []


def test_no_controls_asked_for_is_not_an_error():
    reference = {"human_written": True,
                 "sections": {"intro": {"text": "x", "sections": [0]}}}
    assert score_control(reference, [], skip_bertscore=True) == []


def test_the_report_prints_the_controls_and_says_to_read_them_first():
    score = SummaryScore(
        summariser="integrated", pairs=6,
        rouge={name: 0.3 for name in ROUGE_TYPES},
        bertscore={"f1": 0.837},
        controls=[{"control": "OgbBtDCNELA", "pairs": 6,
                   "rouge": {name: 0.12 for name in ROUGE_TYPES},
                   "bertscore": {"f1": 0.787}}],
    )
    text = report([score])

    assert "CONTROLS" in text
    assert "OgbBtDCNELA" in text
    assert "78.7%" in text
    # The caveat has to be in the table's own output, because the table is
    # what gets pasted into a report and the caveat is what stops 83.7%
    # being read as a strong result.
    assert "does not start at zero" in text


def test_a_score_without_controls_still_reports(tmp_path):
    """Controls cost a pass over the data, so they stay optional - but their
    absence must not break the table."""
    score = SummaryScore(summariser="x", pairs=1,
                         rouge={name: 0.5 for name in ROUGE_TYPES})
    text = report([score])
    assert "CONTROLS" not in text
    assert "x" in text
