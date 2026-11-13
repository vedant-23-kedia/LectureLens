"""Tests for the transcript router and the discourse stage.

The TF-IDF baseline is cheap to fit, so it is trained here on a handful of
sentences and tested properly. DistilBERT is not loaded - a 250MB download in
the test suite would be slow and network-dependent - so only its construction
and its fall-through are covered.
"""

from __future__ import annotations

import json

import pytest

from lecturelens.config import load_config
from lecturelens.routers.transcript_router import (
    LABELS,
    MARKED_LABELS,
    DiscourseDecision,
    TfidfLogRegRouter,
    build_transcript_router,
)


CORPUS = [
    ("The ratio of the sines is called the refractive index.", "definition"),
    ("This phenomenon is known as total internal reflection.", "definition"),
    ("The distance between the pole and the focus is called the focal length.", "definition"),
    ("For example, a magnifying glass is a convex lens.", "example"),
    ("Let's take a mirror of focal length ten centimetres.", "example"),
    ("Suppose we place the object beyond the centre of curvature.", "example"),
    ("Substituting into the mirror formula we get the image distance.", "derivation"),
    ("Therefore the magnification comes out to be minus two.", "derivation"),
    ("Rearranging, one by v plus one by u equals one by f.", "derivation"),
    ("This is very important for your boards.", "exam_hint"),
    ("Remember this, it is frequently asked in the exam.", "exam_hint"),
    ("Make sure you keep in mind the sign convention.", "exam_hint"),
    ("Do subscribe to the channel and comment below.", "off_topic"),
    ("Hello everyone, welcome back to the channel.", "off_topic"),
    ("Thank you so much for watching, see you next time.", "off_topic"),
    ("The ray comes in at this angle and leaves at that angle.", "explanation"),
    ("Now look at the board carefully.", "explanation"),
    ("We have two mirrors facing each other here.", "explanation"),
]


@pytest.fixture(scope="module")
def router() -> TfidfLogRegRouter:
    texts = [text for text, _ in CORPUS]
    labels = [label for _, label in CORPUS]
    return TfidfLogRegRouter(min_confidence=0.4).fit(texts, labels)


# -------------------------------------------------------------------- labels

def test_the_briefs_five_classes_are_all_present():
    for label in ("definition", "example", "derivation", "exam_hint", "off_topic"):
        assert label in LABELS
    assert MARKED_LABELS == LABELS[:5]


def test_a_background_class_exists_alongside_them():
    """Every sentence must be tagged, and most are none of the five.

    Without a background class, ordinary exposition has to be called a
    definition or a derivation, which floods the classes the pipeline acts on.
    """
    assert "explanation" in LABELS
    assert "explanation" not in MARKED_LABELS


# ------------------------------------------------------------------ decisions

def test_predict_returns_a_decision_with_scores(router):
    decision = router.predict("This phenomenon is called refraction.")
    assert decision.label in LABELS
    assert 0.0 <= decision.confidence <= 1.0
    assert set(decision.scores) == set(router.labels)
    assert decision.router == "tfidf_logreg"


def test_scores_form_a_distribution(router):
    scores = router.predict_scores("Therefore we obtain the answer.")
    assert sum(scores.values()) == pytest.approx(1.0, abs=1e-6)


def test_low_confidence_is_flagged_ambiguous():
    router = TfidfLogRegRouter(min_confidence=0.99).fit(
        [t for t, _ in CORPUS], [l for _, l in CORPUS]
    )
    assert router.predict("Something entirely unlike the training data.").ambiguous


def test_batch_matches_one_at_a_time(router):
    texts = [text for text, _ in CORPUS[:6]]
    assert ([d.label for d in router.predict_batch(texts)]
            == [router.predict(t).label for t in texts])


def test_labels_are_plain_strings_not_numpy(router):
    """sklearn returns np.str_, which is not JSON-serialisable.

    It compares equal to str, so the problem would surface only later, when a
    stage tried to cache its own output.
    """
    assert all(type(label) is str for label in router.labels)
    json.dumps(router.predict(CORPUS[0][0]).to_dict())


def test_an_untrained_router_refuses_to_predict():
    with pytest.raises(RuntimeError, match="not trained"):
        TfidfLogRegRouter().predict_scores("anything")


# -------------------------------------------------------------------- fitting

def test_it_learns_the_obvious_cases(router):
    """Not an accuracy claim - the real numbers come from cross-validation.

    This only checks the model fits signal it has seen, so a silently broken
    pipeline (all one class, shuffled labels) fails loudly here.
    """
    assert router.predict("Do subscribe and comment below.").label == "off_topic"
    assert router.predict("This phenomenon is known as dispersion.").label == "definition"


def test_top_features_read_as_cue_phrases(router):
    features = router.top_features(5)
    assert set(features) == set(router.labels)
    assert any("called" in phrase for phrase in features["definition"])


def test_save_and_load_round_trip(router, tmp_path):
    path = tmp_path / "router.joblib"
    router.save(path)
    loaded = TfidfLogRegRouter.load(path)
    assert loaded.labels == router.labels
    text = "Therefore the magnification is minus two."
    assert loaded.predict(text).label == router.predict(text).label


# ------------------------------------------------------------- construction

def test_build_falls_back_when_no_checkpoint_exists(tmp_path):
    config = load_config()
    config.data["transcript_router"]["checkpoint"] = str(tmp_path / "absent.joblib")
    config.data["transcript_router"]["version"] = "tfidf_logreg"
    with pytest.raises(FileNotFoundError, match="transcript-router checkpoint"):
        build_transcript_router(config, device="cpu")


def test_distilbert_without_a_fine_tuned_model_is_rejected(tmp_path):
    """Falling back to the un-finetuned base model would emit random labels."""
    from lecturelens.routers.transcript_router import DistilBertRouter

    router = DistilBertRouter(model_dir=tmp_path / "nope", device="cpu")
    with pytest.raises(FileNotFoundError, match="no fine-tuned DistilBERT"):
        router._load()


def test_decision_round_trips():
    decision = DiscourseDecision(label="exam_hint", confidence=0.9,
                                 scores={"exam_hint": 0.9}, ambiguous=False)
    assert DiscourseDecision(**decision.to_dict()) == decision
