"""Tests for router scoring.

Both gating networks are judged by these numbers, and the whole case for
replacing a router rests on them, so the metrics are pinned against confusion
matrices worked out by hand.
"""

from __future__ import annotations

import json

import pytest

from lecturelens.evaluation.eval_routers import (
    evaluate_board_router,
    report,
    score_router,
)


LABELS = ["printed", "handwriting", "equation", "diagram"]


def test_perfect_prediction_scores_one():
    score = score_router(["printed", "diagram"], ["printed", "diagram"])
    assert score.accuracy == 1.0
    assert score.macro_f1 == 1.0
    assert score.errors == []


def test_accuracy_counts_matches():
    score = score_router(
        ["printed", "printed", "diagram", "equation"],
        ["printed", "diagram", "diagram", "equation"],
    )
    assert score.accuracy == pytest.approx(0.75)
    assert score.n == 4


def test_per_class_precision_and_recall():
    # printed: 2 gold, 1 found; one diagram wrongly called printed.
    truth = ["printed", "printed", "diagram"]
    predicted = ["printed", "diagram", "printed"]
    score = score_router(truth, predicted, labels=LABELS)

    printed = score.per_class["printed"]
    assert printed["support"] == 2
    assert printed["recall"] == pytest.approx(0.5)
    assert printed["precision"] == pytest.approx(0.5)
    assert printed["f1"] == pytest.approx(0.5)


def test_macro_f1_ignores_classes_with_no_gold_examples():
    """Why macro-F1 is reported rather than a plain average over four classes.

    The reference slide lecture contains no handwriting and no equations.
    Averaging a zero F1 over classes that were never on the board would punish
    the router for the dataset rather than for its predictions.
    """
    score = score_router(["printed", "diagram"], ["printed", "diagram"], labels=LABELS)
    assert score.macro_f1 == 1.0
    assert score.per_class["handwriting"]["support"] == 0


def test_macro_f1_punishes_ignoring_a_real_class():
    """Where accuracy flatters and macro-F1 does not."""
    truth = ["printed"] * 9 + ["diagram"]
    predicted = ["printed"] * 10
    score = score_router(truth, predicted, labels=LABELS)
    assert score.accuracy == pytest.approx(0.9)
    assert score.macro_f1 < 0.6


def test_confusion_matrix_rows_are_truth():
    score = score_router(["printed", "diagram"], ["diagram", "diagram"], labels=LABELS)
    assert score.confusion["printed"]["diagram"] == 1
    assert score.confusion["printed"]["printed"] == 0
    assert score.confusion["diagram"]["diagram"] == 1


def test_errors_carry_item_context():
    """So a wrong prediction can be traced back to the frame that caused it."""
    score = score_router(
        ["diagram"], ["printed"],
        items=[{"index": 7, "timestamp": 112, "note": "mixed slide"}],
    )
    assert score.errors[0]["index"] == 7
    assert score.errors[0]["note"] == "mixed slide"


def test_mismatched_lengths_are_rejected():
    with pytest.raises(ValueError, match="gold labels"):
        score_router(["printed"], ["printed", "diagram"])


def test_scoring_nothing_raises():
    with pytest.raises(ValueError, match="nothing to score"):
        score_router([], [])


def test_report_includes_every_class_and_the_matrix():
    score = score_router(["printed", "diagram"], ["printed", "printed"], labels=LABELS)
    text = report(score, "BOARD ROUTER")
    assert "BOARD ROUTER" in text
    for label in LABELS:
        assert label[:8] in text


# ------------------------------------------------------------- the file path

def _write(tmp_path, gold_rows, route_rows):
    labels_path = tmp_path / "labels.json"
    labels_path.write_text(json.dumps({"video_id": "t", "labels": gold_rows}),
                           encoding="utf-8")
    routes_path = tmp_path / "board_route.json"
    routes_path.write_text(json.dumps({"routes": route_rows}), encoding="utf-8")
    return labels_path, routes_path


def test_evaluate_board_router_matches_on_index(tmp_path):
    labels_path, routes_path = _write(
        tmp_path,
        [{"index": 0, "label": "printed", "content": True},
         {"index": 1, "label": "diagram", "content": True}],
        [{"index": 1, "label": "diagram", "timestamp": 2},
         {"index": 0, "label": "printed", "timestamp": 1}],
    )
    score = evaluate_board_router(labels_path, routes_path)
    assert score.n == 2 and score.accuracy == 1.0


def test_content_only_drops_frames_the_taxonomy_cannot_express(tmp_path):
    """An intro card is not printed, handwriting, equation or diagram.

    Scoring it measures the four-class taxonomy rather than the router, so it
    is reported both ways rather than quietly included.
    """
    labels_path, routes_path = _write(
        tmp_path,
        [{"index": 0, "label": "printed", "content": True},
         {"index": 1, "label": "printed", "content": False}],
        [{"index": 0, "label": "printed", "timestamp": 1},
         {"index": 1, "label": "diagram", "timestamp": 2}],
    )
    assert evaluate_board_router(labels_path, routes_path).n == 2
    filtered = evaluate_board_router(labels_path, routes_path, content_only=True)
    assert filtered.n == 1 and filtered.accuracy == 1.0


def test_unrouted_frames_are_skipped(tmp_path):
    labels_path, routes_path = _write(
        tmp_path,
        [{"index": 0, "label": "printed", "content": True},
         {"index": 5, "label": "diagram", "content": True}],
        [{"index": 0, "label": "printed", "timestamp": 1}],
    )
    assert evaluate_board_router(labels_path, routes_path).n == 1
