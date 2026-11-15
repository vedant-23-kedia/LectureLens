"""Bootstrapping discourse labels without an LLM.

The brief bootstraps transcript labels with an LLM and then has a human correct
them. No API key is configured, so this module does the bootstrapping with
**labelling functions** instead - the data-programming approach (Ratner et al.,
Snorkel). Each function is a cheap, high-precision rule that votes for one
class or abstains, and the votes are combined into a single noisy label per
sentence.

This is a defensible substitute rather than a shortcut, and in two ways it is
better for a project that must be reproducible and defended:

- it costs nothing and runs offline, so every number can be regenerated
- the rules are inspectable, so a wrong label can be traced to the rule that
  caused it, which an LLM's labels cannot be

It is still *weak* supervision. The labels are noisy by construction, which is
precisely why the classifier trained on them must be evaluated against a
hand-labelled gold set and never against these labels.

Labels: definition / example / derivation / exam_hint / off_topic.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from dataclasses import dataclass

log = logging.getLogger(__name__)

LABELS = ("definition", "example", "derivation", "exam_hint", "off_topic")
ABSTAIN = None


@dataclass
class Vote:
    label: str
    rule: str
    weight: float = 1.0


def _rx(pattern: str) -> re.Pattern:
    return re.compile(pattern, re.IGNORECASE)


# --- definition: naming a concept and saying what it is ---------------------
_DEFINITION = [
    _rx(r"\bis (?:called|known as|defined as|termed)\b"),
    _rx(r"\bwe call (?:it|this|that)\b"),
    _rx(r"\bis the (?:ratio|measure|distance|angle|point|property|phenomenon)\b"),
    _rx(r"\b(?:this|that) (?:phenomena|phenomenon) is\b"),
    _rx(r"\brefers to\b"),
    _rx(r"\bmeans that\b"),
    _rx(r"\bby definition\b"),
]

# --- example: a concrete instance -------------------------------------------
_EXAMPLE = [
    _rx(r"\bfor (?:example|instance)\b"),
    _rx(r"\be\.?g\.?\b"),
    _rx(r"\bexamples? (?:would be|include|are|is)\b"),
    _rx(r"\bsuppose (?:that|we|you)\b"),
    _rx(r"\blet's (?:say|take|consider)\b"),
    _rx(r"\bconsider a\b"),
    _rx(r"\blike (?:the|a|when) \w+"),
    _rx(r"\bin (?:real life|daily life|practice)\b"),
]

# --- derivation: deriving or manipulating a result --------------------------
_DERIVATION = [
    _rx(r"\bsubstitut(?:e|ing)\b"),
    _rx(r"\brearrang(?:e|ing)\b"),
    _rx(r"\b(?:we|you) (?:get|obtain|arrive at)\b"),
    _rx(r"\btherefore\b"),
    _rx(r"\bhence\b"),
    _rx(r"\bdifferentiat(?:e|ing)\b|\bintegrat(?:e|ing)\b"),
    _rx(r"\bcomes out to be\b"),
    _rx(r"\bequal to\b.*\bdivided by\b"),
    _rx(r"\bformula (?:is|for|becomes)\b"),
    _rx(r"\b1 by [a-z]\b"),          # spoken "1/f", common in Indian lectures
    _rx(r"\bminus\b.*\bplus\b|\bplus\b.*\bminus\b"),
]

# --- exam hint: what to remember for the test -------------------------------
_EXAM_HINT = [
    _rx(r"\b(?:very )?important (?:for|question|topic|point)\b"),
    _rx(r"\b(?:jee|neet|kvpy)\b"),
    # "boards" (plural) is the Indian name for the school-leaving exam, but
    # "board" singular is the thing the lecturer is writing on - the most
    # common noun in the whole corpus. Matching it labelled "now look at the
    # board" as an exam hint, which would have poisoned the training set with
    # the one phrase that appears in every lecture.
    _rx(r"\bboard exams?\b|\bboards\b"),
    _rx(r"\bexams?\b|\bexamination\b"),
    _rx(r"\bremember (?:this|that)\b"),
    _rx(r"\bdo not forget\b|\bdon't forget\b"),
    _rx(r"\bfrequently asked\b|\boften asked\b|\bcommonly asked\b"),
    _rx(r"\bmake sure you\b"),
    _rx(r"\bkeep in mind\b"),
    _rx(r"\bthis (?:will|can) come in\b"),
    _rx(r"\bmark my words\b"),
]

# --- off-topic: housekeeping, promotion, greetings ---------------------------
_OFF_TOPIC = [
    _rx(r"\b(?:subscribe|like the video|comment below|telegram|instagram|handle)\b"),
    _rx(r"\b(?:hello|hi) (?:everyone|guys|students)\b"),
    _rx(r"\bwelcome (?:to|back)\b"),
    _rx(r"\bmy name is\b|\bthis is \w+ here\b"),
    # Self-introduction naming an institution. ASR routinely drops the
    # speaker's own name - "this is [Shreyas] here" - which defeats the
    # pattern above, and that intro was published as an exam hint because it
    # also happened to mention JEE and NEET.
    _rx(r"\b(?:master )?teacher at\b"),
    _rx(r"\b(?:link|description) below\b"),
    _rx(r"\bdoubt session\b|\blive session\b"),
    _rx(r"\bbatch\b.*\bjoin\b|\bjoin\b.*\bbatch\b"),
    _rx(r"\bsee you (?:in|next)\b"),
    _rx(r"\bthank you (?:so much|for watching)\b"),
]

RULE_SETS: dict[str, list[re.Pattern]] = {
    "definition": _DEFINITION,
    "example": _EXAMPLE,
    "derivation": _DERIVATION,
    "exam_hint": _EXAM_HINT,
    "off_topic": _OFF_TOPIC,
}

# Rules differ in how much they should be trusted when two fire at once. An
# exam hint is signalled by unmistakable phrasing, so it outvotes a passing
# "like" that the example rules picked up.
RULE_WEIGHTS: dict[str, float] = {
    "off_topic": 1.6,
    "exam_hint": 1.5,
    "definition": 1.2,
    "derivation": 1.0,
    "example": 0.9,
}


def vote(text: str) -> list[Vote]:
    """Every labelling function's vote on one sentence."""
    votes: list[Vote] = []
    for label, patterns in RULE_SETS.items():
        for pattern in patterns:
            if pattern.search(text):
                votes.append(
                    Vote(label=label, rule=pattern.pattern,
                         weight=RULE_WEIGHTS[label])
                )
    return votes


def weak_label(text: str, default: str | None = None) -> tuple[str | None, float, list[str]]:
    """Combine votes into one label.

    Returns (label, agreement, rules_that_fired). `agreement` is the winning
    class's share of the total weight, which later serves as a confidence: a
    sentence where one class won outright is a far safer training example than
    one where three rules disagreed.
    """
    votes = vote(text)
    if not votes:
        return default, 0.0, []

    # Off-topic wins outright, rather than on points. A sponsor read is a
    # sponsor read however many exam words it contains, and on a weighted vote
    # it loses: "do not forget to smash that like button... preparing for JEE,
    # boards and all such competitive examinations, and subscribe to our
    # channel" fires two exam-hint cues against one off-topic cue, and was
    # published in the notes under "Exam hints at a glance". Promotion is
    # recognisable from a single unambiguous cue in a way the other classes are
    # not, which is what justifies precedence instead of a heavier weight.
    off_topic = [v for v in votes if v.label == "off_topic"]
    if off_topic:
        return "off_topic", 1.0, [v.rule for v in off_topic]

    weights: Counter = Counter()
    for v in votes:
        weights[v.label] += v.weight

    label, best = weights.most_common(1)[0]
    total = sum(weights.values())
    return label, best / total, [v.rule for v in votes if v.label == label]


def label_sentences(
    sentences,
    default: str | None = None,
    min_agreement: float = 0.0,
) -> list[dict]:
    """Weak-label a list of Sentence objects.

    `default` is applied where no rule fires. Leaving it None keeps those
    sentences unlabelled, which is usually right: most lecture speech is
    ordinary explanation that belongs to none of the five classes, and forcing
    it into one would poison the training set.
    """
    out: list[dict] = []
    for sentence in sentences:
        label, agreement, rules = weak_label(sentence.text, default=default)
        if label is not None and agreement < min_agreement:
            label = None
        out.append({
            "index": sentence.index,
            "start": sentence.start,
            "end": sentence.end,
            "text": sentence.text,
            "weak_label": label,
            "agreement": round(agreement, 3),
            "rules": rules[:3],
        })

    covered = sum(1 for row in out if row["weak_label"])
    counts = Counter(row["weak_label"] for row in out if row["weak_label"])
    log.info(
        "weak labels: %d/%d sentences covered (%.0f%%) -> %s",
        covered, len(out), 100 * covered / max(1, len(out)), dict(counts),
    )
    return out
