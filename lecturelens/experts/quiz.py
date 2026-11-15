"""Quiz expert: multiple-choice questions from a fused section.

Three parts, and the middle one is where most quiz generators go wrong.

**What to ask about.** The answer comes first, not the question. Phase 4
labelled every sentence, so the material is already sorted: a *definition*
sentence names a term and says what it is, a *derivation* states a formula, an
*explanation* describes a mechanism. Picking answers from labelled sentences
means the questions are about things the lecturer treated as worth stating,
rather than about whatever noun happened to appear.

**Bloom's level** follows from that label rather than being guessed:

- `definition` -> *remember*: can you recall what this term means
- `explanation` -> *understand*: can you say why this happens
- `derivation` / an equation -> *apply*: can you use this relationship

**Distractors** are the hard part. Random wrong answers make a question
trivial - "which of these is the refractive index: a) refractive index b)
Tuesday c) 7" - while near-synonyms make it unfair. So they are drawn by
embedding similarity inside a band: related enough to be plausible, far enough
to be wrong. That band is `quiz.distractor_similarity_range`, and a question
that cannot fill it is dropped rather than padded, because a question with a
giveaway option teaches nothing.

Question *phrasing* comes from T5 when it is available and from templates
otherwise. The template path is not a placeholder: it produces a well-formed
question from a labelled sentence every time, offline and in milliseconds,
which matters when the alternative is a 900MB download for prettier wording.
"""

from __future__ import annotations

import logging
import random
import re
from dataclasses import dataclass, asdict, field

from lecturelens.experts.base import Expert, ExpertOutput

log = logging.getLogger(__name__)

#: Which Bloom's level a discourse label implies.
BLOOM_BY_LABEL = {
    "definition": "remember",
    "explanation": "understand",
    "example": "understand",
    "derivation": "apply",
}

_WORD = re.compile(r"[A-Za-z][A-Za-z'-]{2,}")

#: A sentence has to actually carry a relationship before a question about it
#: can be an "apply" question. The discourse router labels some plain
#: statements `derivation`, and inheriting the level blindly produced recall
#: questions filed under apply - "the next kind of image is a _____".
_MATHEMATICAL = re.compile(
    r"\b(?:equals?|equal to|divided by|upon|times|formula|ratio|"
    r"minus|plus|square|inverse|proportional|given by)\b|[0-9]|=|/",
    re.IGNORECASE,
)

#: "X is called the Y", "Y is defined as", "the Y is the ratio of..." - the
#: shapes a lecturer uses when naming a thing. The captured group is the term.
_DEFINED_TERM = [
    re.compile(r"\bis called(?: as)?(?: the| a| an)?\s+([a-z][\w\s-]{2,40}?)\s*(?:,|\.|$|which)", re.I),
    re.compile(r"\bis known as(?: the| a| an)?\s+([a-z][\w\s-]{2,40}?)\s*(?:,|\.|$|which)", re.I),
    re.compile(r"\bis defined as(?: the| a| an)?\s+([a-z][\w\s-]{2,40}?)\s*(?:,|\.|$|which)", re.I),
    re.compile(r"^\s*(?:the\s+)?([A-Z][\w\s-]{2,40}?)\s+is\s+(?:the|a|an)\b", re.I),
]


@dataclass
class Question:
    """One multiple-choice question, with its provenance."""

    question: str
    answer: str
    options: list[str]
    bloom: str
    section: int
    timestamp: float
    source: str                      # the sentence or board item it came from
    generator: str                   # "t5" | "template"
    distractor_scores: list[float] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


# ------------------------------------------------------------- answer picking

def defined_term(sentence: str) -> str | None:
    """The term a definition sentence names, if it names one plainly."""
    for pattern in _DEFINED_TERM:
        match = pattern.search(sentence)
        if match:
            term = " ".join(match.group(1).split()).strip(" .,:;")
            if 2 < len(term) < 48 and len(_WORD.findall(term)) <= 5:
                return term
    return None


def candidate_answers(section: dict, key_terms: list[str]) -> list[dict]:
    """Things in this section worth asking about, best first."""
    found: list[dict] = []
    for sentence in section.get("sentences", []):
        if sentence.get("off_topic"):
            continue
        label = sentence.get("label")
        if label == "definition":
            term = defined_term(sentence["text"])
            if term:
                found.append({
                    "answer": term, "source": sentence["text"],
                    "bloom": BLOOM_BY_LABEL.get(label, "remember"),
                    "timestamp": float(sentence.get("start", section["start"])),
                })

    # Derivations carry the relationships, which is what "apply" tests. The
    # level comes from the lecturer's own move rather than from a guess about
    # difficulty, which is the point of having tagged the sentences at all.
    for sentence in section.get("sentences", []):
        if sentence.get("off_topic") or sentence.get("label") != "derivation":
            continue
        if not _MATHEMATICAL.search(sentence["text"]):
            continue
        term = next(
            (t for t in key_terms if t.lower() in sentence["text"].lower()), None
        )
        if term and not any(term.lower() == f["answer"].lower() for f in found):
            found.append({
                "answer": term, "source": sentence["text"], "bloom": "apply",
                "timestamp": float(sentence.get("start", section["start"])),
            })

    # Key terms are the fallback: they are what the section is about even when
    # no sentence states a definition in a recognisable shape.
    for term in key_terms:
        if any(term.lower() == f["answer"].lower() for f in found):
            continue
        support = next(
            (s["text"] for s in section.get("sentences", [])
             if not s.get("off_topic") and term.lower() in s["text"].lower()),
            None,
        )
        if support:
            found.append({
                "answer": term, "source": support, "bloom": "understand",
                "timestamp": float(section["start"]),
            })
    return found


# ---------------------------------------------------------------- distractors

def pick_distractors(
    answer: str,
    pool: list[str],
    model,
    count: int,
    low: float,
    high: float,
) -> tuple[list[str], list[float]]:
    """Wrong options that are plausible but definitely wrong.

    Similarity has to sit inside a band. Too far and the question answers
    itself; too near and there is no defensible right answer - "focal length"
    against "focal distance" is not a fair question.
    """
    options = [p for p in pool if p.lower().strip() != answer.lower().strip()]
    if not options or model is None:
        return [], []

    import numpy as np

    vectors = model.encode([answer] + options, normalize_embeddings=True)
    target, others = vectors[0], vectors[1:]
    scores = others @ target

    banded = [
        (options[i], float(scores[i])) for i in range(len(options))
        if low <= scores[i] <= high
    ]
    banded.sort(key=lambda pair: -pair[1])

    chosen = banded[:count]
    return [text for text, _ in chosen], [round(s, 4) for _, s in chosen]


# ------------------------------------------------------------------ phrasing

_T5 = None


def question_from_t5(sentence: str, answer: str, model_name: str, device: str) -> str:
    """Ask T5 to phrase the question, with the answer highlighted."""
    global _T5
    if _T5 is None:
        from transformers import pipeline

        log.info("loading question generator %s", model_name)
        _T5 = pipeline("text2text-generation", model=model_name,
                       device=0 if device == "cuda" else -1)

    index = sentence.lower().find(answer.lower())
    if index < 0:
        highlighted = f"<hl> {answer} <hl> {sentence}"
    else:
        highlighted = (
            sentence[:index] + " <hl> " + sentence[index:index + len(answer)]
            + " <hl> " + sentence[index + len(answer):]
        )
    out = _T5(f"generate question: {highlighted} </s>", max_length=64,
              num_beams=4, do_sample=False)
    return out[0]["generated_text"].strip()


def question_from_template(answer: str, bloom: str, source: str) -> str:
    """A well-formed question without a 900MB download.

    Phrased from the Bloom's level rather than from the sentence, so the
    question asks the kind of thing that level is about.
    """
    quoted = _clip(blank_out(source, answer))
    if bloom == "remember":
        return f"Which term completes the definition: \"{quoted}\"?"
    if bloom == "apply":
        return f"Which quantity or relationship completes this: \"{quoted}\"?"
    return f"Which concept completes this explanation: \"{quoted}\"?"


def blank_out(source: str, answer: str, placeholder: str = "_____") -> str:
    """Hide the answer inside the sentence the question quotes.

    Without this the question gives itself away: "Which concept is being
    explained here: 'the next kind of image that can be formed is a virtual
    image'?" with the answer "virtual image". Quoting the lecturer is what
    grounds the question in the lecture; leaving the answer visible makes it
    a reading exercise.
    """
    if not answer:
        return source
    pattern = re.compile(re.escape(answer), re.IGNORECASE)
    blanked = pattern.sub(placeholder, source)
    # Also hide a bare plural/singular variant, which otherwise survives.
    for variant in {answer.rstrip("s"), answer + "s"} - {answer}:
        if len(variant) > 3:
            blanked = re.compile(re.escape(variant), re.IGNORECASE).sub(
                placeholder, blanked)
    return blanked


def _clip(text: str, limit: int = 140) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + "..."


# ------------------------------------------------------------------- the expert

class QuizExpert(Expert):
    """Builds MCQs for one section, given the lecture's answer pool."""

    name = "quiz"
    modality = "text"

    def __init__(
        self,
        generator: str = "template",
        t5_model: str = "valhalla/t5-base-qg-hl",
        per_section: int = 2,
        distractors: int = 3,
        similarity_range: tuple[float, float] = (0.4, 0.8),
        device: str = "cpu",
        embedder=None,
        seed: int = 0,
    ):
        self.generator = generator
        self.t5_model = t5_model
        self.per_section = per_section
        self.distractors = distractors
        self.low, self.high = similarity_range
        self.device = device
        self.embedder = embedder
        self.random = random.Random(seed)

    def phrase(self, source: str, answer: str, bloom: str) -> tuple[str, str]:
        if self.generator == "t5":
            try:
                return question_from_t5(source, answer, self.t5_model, self.device), "t5"
            except Exception as exc:
                log.warning("T5 question generation failed (%s); using templates", exc)
        return question_from_template(answer, bloom, source), "template"

    def process(self, item) -> ExpertOutput:
        """`item` is {"section": fused section, "key_terms": [...], "pool": [...]}."""
        section = item["section"]
        pool = item.get("pool") or []
        candidates = candidate_answers(section, item.get("key_terms") or [])

        questions: list[Question] = []
        for candidate in candidates:
            if len(questions) >= self.per_section:
                break
            options, scores = pick_distractors(
                candidate["answer"], pool, self.embedder,
                self.distractors, self.low, self.high,
            )
            if len(options) < self.distractors:
                # Dropped, not padded. A question with a giveaway option
                # teaches nothing and flatters the quiz's apparent size.
                continue

            text, generator = self.phrase(
                candidate["source"], candidate["answer"], candidate["bloom"]
            )
            choices = options + [candidate["answer"]]
            self.random.shuffle(choices)
            questions.append(Question(
                question=text,
                answer=candidate["answer"],
                options=choices,
                bloom=candidate["bloom"],
                section=section["index"],
                timestamp=candidate["timestamp"],
                source=_clip(candidate["source"], 200),
                generator=generator,
                distractor_scores=scores,
            ))

        return ExpertOutput(
            modality="text",
            content=[q.to_dict() for q in questions],
            confidence=1.0 if questions else 0.0,
            start=float(section["start"]),
            end=float(section["end"]),
            meta={"candidates": len(candidates), "questions": len(questions)},
        )
