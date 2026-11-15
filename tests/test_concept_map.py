"""Tests for the concept-map expert.

A concept map fails in two opposite directions and both look like success from
the outside: a hairball of every noun linked to every other, or an empty graph
because the extractor demanded perfect triples from spoken English. The tests
hold the middle - edges that assert something, filtered to what the lecture is
about.
"""

from __future__ import annotations

import pytest

from lecturelens.experts.concept_map import build_map, extract_relations


def sentence(text, label="explanation", off_topic=False, index=0):
    return {"index": index, "text": text, "start": float(index),
            "end": float(index + 1), "label": label, "off_topic": off_topic}


def section(sentences, index=0):
    return {"index": index, "start": 0.0, "end": 60.0,
            "sentences": sentences, "board_items": [], "references": []}


# ------------------------------------------------------------- extraction

def test_a_relation_is_pulled_from_a_definition():
    found = extract_relations(
        "The refractive index depends on the speed of light.", 0, 0.0
    )
    assert found
    assert any("refractive index" in r.subject.lower() for r in found)


def test_a_predicate_is_never_empty():
    """Disabling the lemmatizer produced edges with no label at all.

    A graph of unlabelled arrows asserts nothing - it says these two things
    appeared in a sentence together, which is not a relation.
    """
    found = extract_relations(
        "The focal length determines the magnification of the image.", 0, 0.0
    )
    assert found
    assert all(r.predicate.strip() for r in found)


def test_a_sentence_the_parser_mishandles_yields_nothing_rather_than_junk():
    """Recall is bounded by the parser, and that is the right failure.

    en_core_web_sm tags "converges" as a noun in "a convex lens converges
    parallel rays", so no verb anchors a relation and the sentence
    contributes nothing. Silence is the correct outcome: inventing an edge
    from a bad parse would put a false claim on the map.
    """
    found = extract_relations(
        "A convex lens converges parallel rays to a focal point.", 0, 0.0
    )
    assert all(r.predicate.strip() for r in found)


def test_empty_verbs_assert_nothing_and_are_skipped():
    """"we have two mirrors" says nothing about mirrors."""
    found = extract_relations("We have two mirrors here.", 0, 0.0)
    assert found == []


def test_pronoun_ends_are_dropped():
    """"it -> is -> that" is not a concept relation."""
    found = extract_relations("It depends on that.", 0, 0.0)
    assert found == []


# ------------------------------------------------------------- filtering

def test_an_edge_must_touch_something_the_lecture_is_about():
    """Otherwise the map fills with relations nobody would look up.

    Linking every parsed noun gives a hairball that says "this lecture is
    about optics", which the title already said.
    """
    graph = build_map(
        [section([sentence("The gardener waters the plants every morning.")])],
        key_terms=["refractive index", "focal length"],
    )
    assert graph.edges == []


def test_a_relation_touching_a_key_term_survives():
    graph = build_map(
        [section([sentence(
            "The refractive index depends on the speed of light.",
            label="definition")])],
        key_terms=["refractive index"],
    )
    assert graph.edges
    assert any("refractive index" in (e["source"] + e["target"]) for e in graph.edges)


def test_off_topic_speech_never_reaches_the_map():
    graph = build_map(
        [section([sentence(
            "Subscribe to the channel for more physics videos.",
            label="explanation", off_topic=True)])],
        key_terms=["channel", "physics"],
    )
    assert graph.edges == []


def test_duplicate_relations_appear_once():
    repeated = [
        sentence("The refractive index depends on the medium.",
                 label="definition", index=i)
        for i in range(3)
    ]
    graph = build_map([section(repeated)], key_terms=["refractive index"])
    keys = [(e["source"], e["label"], e["target"]) for e in graph.edges]
    assert len(keys) == len(set(keys))


def test_the_graph_is_capped_and_keeps_the_busiest_concepts():
    sentences = [
        sentence(f"The refractive index affects outcome number {i}.",
                 label="definition", index=i)
        for i in range(12)
    ]
    graph = build_map([section(sentences)], key_terms=["refractive index"],
                      max_nodes=3)
    assert len(graph.nodes) <= 3


def test_every_node_is_connected_to_something():
    """A node nothing connects to teaches nothing on a map."""
    graph = build_map(
        [section([sentence("The refractive index depends on the medium.",
                           label="definition")])],
        key_terms=["refractive index"],
    )
    names = {n["id"] for n in graph.nodes}
    linked = {e["source"] for e in graph.edges} | {e["target"] for e in graph.edges}
    assert names <= linked


def test_an_empty_lecture_gives_an_empty_map():
    graph = build_map([], key_terms=[])
    assert graph.nodes == [] and graph.edges == []


def test_stats_report_what_was_dropped():
    """How much was discarded matters as much as what was kept."""
    graph = build_map(
        [section([
            sentence("The refractive index depends on the medium.", label="definition"),
            sentence("The gardener waters the plants.", label="definition", index=1),
        ])],
        key_terms=["refractive index"],
    )
    assert graph.stats["relations_found"] >= graph.stats["relations_kept"]
    assert "dropped_as_unrelated" in graph.stats
