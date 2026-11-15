"""Concept-map expert: what the lecture connects to what.

A concept map is only useful if its edges mean something. Two failure modes to
avoid, and they pull in opposite directions:

- **A bag of nouns.** Link every noun to every other noun that co-occurs and
  you get a hairball that says "this lecture is about optics", which the title
  already said.
- **An empty graph.** Demand perfectly formed relations and a transcript of
  spoken English yields almost nothing, because people do not speak in triples.

So relations are extracted from the dependency parse - subject, verb, object -
and then **filtered by the lecture's own key terms**. An edge survives only if
at least one end is something Phase 6 already identified as a concept of this
lecture. That keeps "refractive index -> ratio of sines" and drops
"you -> see -> it".

Relation extraction is spaCy here rather than an LLM. The config offers both;
with no provider configured this is the path that runs, and it is a real
dependency parse rather than a stand-in - the same parser the cleaning stage
already loads.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, asdict, field

log = logging.getLogger(__name__)

_NLP = None

#: Verbs that assert a relation worth drawing. A lecturer says "is called",
#: "depends on", "is given by"; they also say "we have" and "you can see",
#: which assert nothing about the subject.
_EMPTY_VERBS = frozenset({
    "have", "has", "had", "see", "look", "take", "get", "go", "come", "know",
    "say", "do", "make", "want", "think", "use", "put", "let", "talk",
})

_PRONOUNS = frozenset({
    "it", "this", "that", "they", "them", "these", "those", "we", "you", "i",
    "he", "she", "there", "here", "something", "anything", "one",
})


@dataclass
class Relation:
    """One edge: subject -- predicate --> object."""

    subject: str
    predicate: str
    object: str
    section: int
    timestamp: float
    sentence: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ConceptMap:
    nodes: list[dict] = field(default_factory=list)
    edges: list[dict] = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def _load_spacy(model: str = "en_core_web_sm"):
    global _NLP
    if _NLP is None:
        import spacy

        log.info("loading spaCy %s for relation extraction", model)
        # The lemmatizer stays enabled: predicates are read from
        # `token.lemma_`, and disabling it silently produced edges with no
        # label at all - a graph of arrows meaning nothing.
        _NLP = spacy.load(model, disable=["ner"])
    return _NLP


def _phrase(token) -> str:
    """A noun with its modifiers - "refractive index", not "index"."""
    words = [t.text for t in token.subtree
             if t.dep_ in ("compound", "amod", "nmod") or t is token]
    text = " ".join(words).strip()
    return " ".join(text.split())


def extract_relations(
    sentence: str, section: int, timestamp: float, model: str = "en_core_web_sm",
) -> list[Relation]:
    """Subject-verb-object triples from one sentence's dependency parse."""
    nlp = _load_spacy(model)
    found: list[Relation] = []

    for sent in nlp(sentence).sents:
        for token in sent:
            if token.pos_ not in ("VERB", "AUX"):
                continue
            if token.lemma_.lower() in _EMPTY_VERBS:
                continue

            subjects = [c for c in token.children if c.dep_ in ("nsubj", "nsubjpass")]
            objects = [c for c in token.children
                       if c.dep_ in ("dobj", "attr", "pobj", "oprd", "acomp")]
            # "is given by X" / "depends on X" - the object sits under a
            # preposition, which is how most lecture relations are phrased.
            for child in token.children:
                if child.dep_ == "prep":
                    objects.extend(c for c in child.children if c.dep_ == "pobj")

            for subject in subjects:
                for obj in objects:
                    head, tail = _phrase(subject), _phrase(obj)
                    if not head or not tail or head.lower() == tail.lower():
                        continue
                    if head.lower() in _PRONOUNS or tail.lower() in _PRONOUNS:
                        continue
                    predicate = (token.lemma_ or token.text).lower().strip()
                    if not predicate:
                        continue
                    found.append(Relation(
                        subject=head,
                        predicate=predicate,
                        object=tail,
                        section=section,
                        timestamp=timestamp,
                        sentence=sentence[:200],
                    ))
    return found


def _matches_concept(text: str, concepts: set[str]) -> str | None:
    """The key term this phrase refers to, if any."""
    lowered = text.lower()
    for concept in concepts:
        if concept in lowered or lowered in concept:
            return concept
    return None


def build_map(
    sections: list[dict],
    key_terms: list[str],
    max_nodes: int = 60,
    model: str = "en_core_web_sm",
) -> ConceptMap:
    """Relations across the lecture, kept only where they touch a key term."""
    concepts = {t.lower() for t in key_terms if t}
    relations: list[Relation] = []

    for section in sections:
        for sentence in section.get("sentences", []):
            if sentence.get("off_topic"):
                continue
            # Definitions and explanations are where relations are asserted;
            # a derivation is mostly symbols read aloud.
            if sentence.get("label") not in ("definition", "explanation", "example"):
                continue
            relations.extend(extract_relations(
                sentence["text"], section["index"],
                float(sentence.get("start", section["start"])), model,
            ))

    # An edge survives only if it touches something the lecture is about.
    # Without this the graph fills with "angle -> make -> ray" and says
    # nothing a reader could not have guessed from the title.
    kept: list[dict] = []
    degree: dict[str, int] = {}
    seen: set[tuple[str, str, str]] = set()

    for relation in relations:
        head = _matches_concept(relation.subject, concepts)
        tail = _matches_concept(relation.object, concepts)
        if not (head or tail):
            continue
        a = head or relation.subject.lower()
        b = tail or relation.object.lower()
        if a == b:
            continue
        key = (a, relation.predicate, b)
        if key in seen:
            continue
        seen.add(key)
        degree[a] = degree.get(a, 0) + 1
        degree[b] = degree.get(b, 0) + 1
        kept.append({
            "source": a, "target": b, "label": relation.predicate,
            "section": relation.section, "timestamp": relation.timestamp,
            "sentence": relation.sentence,
        })

    # Busiest concepts first when the graph has to be trimmed: a node nothing
    # connects to teaches nothing on a map.
    ranked = sorted(degree, key=lambda n: -degree[n])[:max_nodes]
    allowed = set(ranked)
    edges = [e for e in kept if e["source"] in allowed and e["target"] in allowed]

    nodes = [
        {"id": name, "label": name, "degree": degree[name],
         "is_key_term": name in concepts}
        for name in ranked
        if any(e["source"] == name or e["target"] == name for e in edges)
    ]

    return ConceptMap(
        nodes=nodes, edges=edges,
        stats={
            "relations_found": len(relations),
            "relations_kept": len(edges),
            "nodes": len(nodes),
            "key_terms": len(concepts),
            "dropped_as_unrelated": len(relations) - len(kept),
        },
    )
