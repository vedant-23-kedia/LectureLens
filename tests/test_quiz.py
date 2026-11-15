"""Tests for the quiz expert.

The distractors are where a quiz generator usually fails, and the failure is
invisible unless you look: random wrong answers make every question trivial,
near-synonyms make them unfair, and either way the quiz still has the right
number of questions in it.
"""

from __future__ import annotations

import pytest

from lecturelens.experts.quiz import (
    BLOOM_BY_LABEL,
    QuizExpert,
    blank_out,
    candidate_answers,
    defined_term,
    pick_distractors,
    question_from_template,
)


class FakeEmbedder:
    """Deterministic encoder: similarity falls off with edit distance.

    A real sentence encoder in a unit test makes it slow and its assertions
    dependent on a downloaded checkpoint.
    """

    def encode(self, texts, normalize_embeddings=True):
        import numpy as np

        anchor = texts[0]
        vectors = []
        for text in texts:
            shared = len(set(text.lower().split()) & set(anchor.lower().split()))
            total = max(1, len(set(text.lower().split()) | set(anchor.lower().split())))
            score = shared / total
            vectors.append([score, (1 - score**2) ** 0.5])
        return np.array(vectors, dtype=float)


def sentence(text, label="explanation", off_topic=False, index=0):
    return {"index": index, "text": text, "start": float(index),
            "end": float(index + 1), "label": label, "off_topic": off_topic,
            "exam_hint": False, "ambiguous": False}


def section(sentences, index=0):
    return {"index": index, "start": 0.0, "end": 60.0,
            "sentences": sentences, "board_items": [], "references": []}


# ------------------------------------------------------------ answer picking

@pytest.mark.parametrize("text,expected", [
    ("That certain angle is called as the angle of deviation, which is...",
     "angle of deviation"),
    ("This phenomenon is known as total internal reflection.",
     "total internal reflection"),
    ("Refraction is defined as the bending of light.", "the bending of light"),
])
def test_a_definition_sentence_yields_its_term(text, expected):
    term = defined_term(text)
    assert term and expected.split()[-1] in term.lower()


def test_an_ordinary_sentence_defines_nothing():
    assert defined_term("Now look at the board carefully.") is None


def test_bloom_level_follows_the_discourse_label():
    """The level comes from the lecturer's own move, not a guess at difficulty."""
    assert BLOOM_BY_LABEL["definition"] == "remember"
    assert BLOOM_BY_LABEL["derivation"] == "apply"
    assert BLOOM_BY_LABEL["explanation"] == "understand"


def test_off_topic_speech_is_never_quizzed():
    found = candidate_answers(section([
        sentence("Subscribe to the channel for more videos.",
                 label="off_topic", off_topic=True),
    ]), key_terms=["channel"])
    assert found == []


def test_a_plain_statement_is_not_an_apply_question():
    """The router labels some plain statements `derivation`.

    Inheriting the level blindly filed recall questions under apply - "the
    next kind of image is a _____" - so an apply candidate has to carry an
    actual relationship.
    """
    found = candidate_answers(section([
        sentence("The next kind of image that can be formed is a virtual image.",
                 label="derivation"),
    ]), key_terms=["virtual image"])
    assert all(f["bloom"] != "apply" for f in found)


def test_a_real_relationship_is_an_apply_question():
    found = candidate_answers(section([
        sentence("The magnification is given by image height divided by object height.",
                 label="derivation"),
    ]), key_terms=["magnification"])
    assert any(f["bloom"] == "apply" for f in found)


# ------------------------------------------------------------- the question

def test_the_answer_is_hidden_in_the_quoted_sentence():
    """Otherwise the question answers itself.

    "Which concept is explained here: 'the next kind of image is a virtual
    image'?" with the answer "virtual image" is a reading exercise.
    """
    blanked = blank_out(
        "the next kind of image that can be formed is a virtual image",
        "virtual image",
    )
    assert "virtual image" not in blanked
    assert "_____" in blanked


def test_plural_and_singular_are_both_hidden():
    blanked = blank_out("these laws apply to plane mirrors everywhere", "plane mirror")
    assert "plane mirror" not in blanked


def test_the_question_text_never_contains_its_answer():
    text = question_from_template(
        "virtual image", "understand",
        "the next kind of image that can be formed is a virtual image",
    )
    assert "virtual image" not in text


# ------------------------------------------------------------- distractors

def test_distractors_are_related_but_not_synonyms():
    options, scores = pick_distractors(
        "convex lens",
        ["concave lens", "convex lens", "focal length", "Tuesday afternoon"],
        FakeEmbedder(), count=2, low=0.1, high=0.9,
    )
    assert "convex lens" not in options
    assert all(0.1 <= s <= 0.9 for s in scores)


def test_the_answer_is_never_offered_as_a_distractor():
    options, _ = pick_distractors(
        "focal length", ["focal length", "FOCAL LENGTH", "mirror formula"],
        FakeEmbedder(), count=3, low=0.0, high=1.0,
    )
    assert not any(o.lower() == "focal length" for o in options)


def test_without_an_embedder_there_are_no_distractors():
    """Silently returning random options would look like a working quiz."""
    assert pick_distractors("x", ["a", "b"], None, 3, 0.4, 0.8) == ([], [])


def test_a_question_short_of_distractors_is_dropped_not_padded():
    """A question with a giveaway option teaches nothing.

    Padding would keep the question count up and the quiz worthless.
    """
    expert = QuizExpert(embedder=FakeEmbedder(), distractors=3, per_section=5)
    questions = expert.process({
        "section": section([
            sentence("That angle is called as the angle of deviation, which is...",
                     label="definition"),
        ]),
        "key_terms": ["angle of deviation"],
        "pool": ["angle of deviation"],      # nothing else to draw from
    }).content
    assert questions == []


# ----------------------------------------------------------------- the whole

def test_a_question_has_exactly_one_correct_option():
    expert = QuizExpert(embedder=FakeEmbedder(), distractors=2, per_section=3,
                        similarity_range=(0.0, 1.0))
    questions = expert.process({
        "section": section([
            sentence("That angle is called as the angle of deviation, which is...",
                     label="definition"),
        ]),
        "key_terms": ["angle of deviation"],
        "pool": ["angle of deviation", "focal length", "radius of curvature",
                 "principal axis"],
    }).content
    assert questions
    question = questions[0]
    assert question["answer"] in question["options"]
    assert len(question["options"]) == 3
    assert len(set(question["options"])) == 3


def test_the_generator_that_ran_is_reported():
    expert = QuizExpert(generator="template", embedder=FakeEmbedder(),
                        distractors=1, per_section=1,
                        similarity_range=(0.0, 1.0))
    questions = expert.process({
        "section": section([
            sentence("This phenomenon is known as total internal reflection.",
                     label="definition"),
        ]),
        "key_terms": ["total internal reflection"],
        "pool": ["total internal reflection", "critical angle", "focal length"],
    }).content
    assert questions and questions[0]["generator"] == "template"


def test_an_empty_section_produces_no_questions():
    expert = QuizExpert(embedder=FakeEmbedder())
    assert expert.process({"section": section([]), "key_terms": [],
                           "pool": []}).content == []
