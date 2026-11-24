"""Turning per-section notes into a study document organised by topic.

The notes this project produced were faithful to the video and shaped by it:
one heading per keyframe-derived section, a timestamp on every heading, a
transcript folded under each, a list of key terms after each. The animated
history lecture came out at 11,577 words across 37 headings. That is a
record of a lecture, and the review asked for something else - something to
revise from.

The reorganisation has to come from a model, and that is a risk worth being
explicit about, because every earlier fabrication in this project came from a
model being given room. Two things hold it down:

1. **It never sees the lecture.** The input is the section summaries that
   were already written, already checked for ungrounded numbers, already
   repaired for partial dates. Nothing enters here that was not already in
   the notes, so this pass can lose material or garble it, but it has no
   source of new facts beyond its own memory - and the prompt forbids that
   in the same words the section prompt uses.

2. **Grouping and writing are separate calls.** The grouping call sees only
   section *titles* and answers with indices; it cannot invent content
   because it is never asked for any. The writing call then works on one
   topic at a time, with that topic's own text in front of it.

The output is checked by `lecturelens.evaluation.eval_notes` exactly as the
section notes are, and the per-section notes are kept beside it, so any claim
in the study document can be traced back to the section it came from.
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field

log = logging.getLogger(__name__)

#: Topics in a finished document. Fewer than this and a topic spans unrelated
#: ideas; more and the contents page is as long as the old heading list was.
MIN_TOPICS, MAX_TOPICS = 4, 10

#: Seconds to wait after a grouping attempt comes back unusable, one
#: entry per attempt. The last is 0 because there is nothing after it.
#: Sized for a free-tier quota, which is what empties these completions:
#: the client's own retries are seconds apart and do not outlast one.
GROUPING_BACKOFF = (20, 45, 0)


@dataclass
class Topic:
    """One chapter of the study document."""
    title: str
    sections: list[int]
    body: str = ""
    formulas: list[str] = field(default_factory=list)
    definitions: list[str] = field(default_factory=list)
    hints: list[str] = field(default_factory=list)
    figures: list[dict] = field(default_factory=list)
    start: float = 0.0


GROUPING_SYSTEM = (
    "You organise lecture notes for revision.\n\n"
    "You are given the headings of a lecture in order. Group them into the "
    "topics a textbook chapter would use, and name each topic.\n\n"
    "Rules:\n"
    "- Every heading goes into exactly one topic. Use every index once.\n"
    "- Keep the lecture's order. Topics do not interleave.\n"
    "- A topic is a concept, not a span of time. Merge consecutive headings "
    "that are the same idea continued; split a heading's group only where the "
    "subject genuinely changes.\n"
    "- Name topics as a syllabus would: 'Reflection at a spherical mirror', "
    "not 'Part 3' and not 'The lecturer explains mirrors'.\n"
    "- Produce about {target} topics. Going one or two either side is fine "
    "where the subject demands it; returning one topic per heading is not - "
    "that is the structure you were asked to replace.\n"
    "- Answer with JSON only, no prose around it: "
    '{"topics": [{"title": "...", "sections": [0, 1, 2]}]}'
)


def target_topics(count: int) -> int:
    """How many topics a lecture of this many sections should become.

    Roughly a third, which is what it takes to actually merge anything. The
    first attempt left the count to the model inside a range, and on an
    eight-section lecture it returned eight topics - the original structure
    with new headings on it, which is the fault rather than the fix.
    """
    return max(MIN_TOPICS, min(MAX_TOPICS, round(count / 3) or MIN_TOPICS))

WRITING_SYSTEM = (
    "You are condensing a student's lecture notes into one topic of a "
    "revision document.\n\n"
    "You are given notes already written from the lecture. Rewrite them as a "
    "tight, exam-ready treatment of this one topic.\n\n"
    "Rules:\n"
    "- Use only what you are given. Do not add facts, examples, formulas, "
    "numbers or dates from your own knowledge, however well you know the "
    "topic. If the notes do not say it, it does not go in.\n"
    "- Cut repetition hard. The notes were written section by section and say "
    "the same thing several times; say it once, in the best place.\n"
    "- Lead with a short paragraph explaining the concept. Follow it with "
    "bullet points for the things worth memorising: definitions, conditions, "
    "results, worked relationships.\n"
    "- Never mention the recording. No 'the lecturer', 'the board', 'the "
    "slide', 'this section', 'the video', 'as shown above'. Write the "
    "subject, not the lesson.\n"
    "- Keep mathematics in LaTeX, inline as $...$ and displayed as $$...$$. "
    "Keep every formula that was given to you and do not alter one.\n"
    "- Keep a partial date partial. If the notes say 'the late 80s', write "
    "'the late 80s'. Never supply a century that is not there.\n"
    "- No heading: the topic's title is added around your answer.\n"
    "- Be concise. Aim for 120 to 250 words plus the bullets, and write less "
    "where the topic is small."
)


#: How much of a section to show the grouping call. Enough to recognise the
#: subject, short enough that thirty-five of them fit in one prompt.
DIGEST_CHARS = 220


def _digest(section: dict, index: int) -> str:
    """What a section is about, in one line.

    Headings alone are not enough, and on this material they are nothing at
    all: every section of every cached lecture has an empty title, so the
    first version of this sent "0. Section 1, 1. Section 2, ..." and the
    model answered with "Introduction", "Core Principles", "Applications"
    and "Summary and Outlook" - four headings invented out of no information
    whatever. The opening of a section's own notes is what lets the grouping
    name a topic after its subject.
    """
    title = str(section.get("title") or "").strip()
    body = " ".join(str(section.get("summary") or "").split())
    if len(body) > DIGEST_CHARS:
        body = body[:DIGEST_CHARS].rsplit(" ", 1)[0] + "..."
    terms = ", ".join(str(t) for t in (section.get("key_terms") or [])[:6])

    line = f"{index}."
    if title:
        line += f" [{title}]"
    if body:
        line += f" {body}"
    if terms:
        line += f"\n   key terms: {terms}"
    return line


def _titles_prompt(sections: list[dict]) -> str:
    lines = [_digest(s, i) for i, s in enumerate(sections)]
    return ("The lecture, section by section, in order:\n\n"
            + "\n\n".join(lines)
            + "\n\nGroup them into topics now. JSON only.")


def _parse_grouping(reply: str, count: int) -> list[Topic] | None:
    """Read the model's grouping, or reject it.

    Rejected rather than patched when indices are missing or duplicated: a
    partial grouping silently drops part of the lecture out of the document,
    which is the one failure a reader cannot see.
    """
    match = re.search(r"\{.*\}", reply or "", re.S)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
        raw = data["topics"]
    except (ValueError, KeyError, TypeError):
        return None

    topics, seen = [], set()
    for entry in raw:
        try:
            indices = [int(i) for i in entry["sections"]]
            title = str(entry["title"]).strip()
        except (ValueError, KeyError, TypeError):
            return None
        indices = [i for i in indices if 0 <= i < count]
        if not title or not indices or seen.intersection(indices):
            return None
        seen.update(indices)
        topics.append(Topic(title=title, sections=sorted(indices)))

    if len(seen) != count:
        log.warning("grouping covered %d of %d sections; rejected",
                    len(seen), count)
        return None
    return topics


def group_by_runs(sections: list[dict], target: int = 7) -> list[Topic]:
    """A grouping with no model involved, for when the call cannot be made.

    Consecutive sections are chunked evenly and the topic takes the first
    member's heading. It is a worse document than the model produces - the
    boundaries fall where arithmetic puts them, not where the subject changes
    - but it is an honest one, and it means a missing API key costs quality
    rather than the whole feature.
    """
    if not sections:
        return []
    target = max(1, min(target, len(sections)))
    size = len(sections) / target
    topics = []
    for n in range(target):
        start, end = int(round(n * size)), int(round((n + 1) * size))
        members = list(range(start, min(end, len(sections))))
        if not members:
            continue
        title = sections[members[0]].get("title") or f"Part {n + 1}"
        topics.append(Topic(title=str(title), sections=members))
    return topics


def plan_topics(sections: list[dict], config) -> list[Topic]:
    """Group the lecture's sections into topics."""
    if not sections:
        return []
    if config is None:
        return group_by_runs(sections, target_topics(len(sections)))

    from lecturelens.llm_client import complete

    target = target_topics(len(sections))
    prompt = _titles_prompt(sections)
    # `.replace`, not `.format`: the prompt ends with a JSON example, and
    # `{"topics": ...}` is a format field as far as str.format is concerned.
    # It raised KeyError and every lecture fell back to runs.
    system = GROUPING_SYSTEM.replace("{target}", str(target))

    # Asked twice before giving up. The grouping is one call deciding the
    # whole shape of the document, and the thirty-five-section lecture lost
    # it to a single empty completion - a transient the provider returns
    # under load. Falling back to arithmetic boundaries for that is a poor
    # trade when a retry costs one request.
    #
    # The waits between attempts are the point, not the attempt count. The
    # client's own retries are seconds apart, and what empties a completion
    # here is a free-tier quota measured in minutes: three lectures in a row
    # lost their grouping to it, each falling back to arithmetic boundaries
    # and generic headings while the model, asked again a minute later,
    # answered correctly every time.
    topics = None
    for attempt, wait in enumerate(GROUPING_BACKOFF, start=1):
        try:
            reply = complete(prompt, system=system, config=config)
        except Exception as exc:
            log.warning("topic grouping failed (%s)", exc)
            reply = ""
        topics = _parse_grouping(reply or "", len(sections))
        if topics:
            break
        if wait:
            log.warning("topic grouping attempt %d was unusable; waiting %ds",
                        attempt, wait)
            time.sleep(wait)
        else:
            log.warning("topic grouping attempt %d was unusable", attempt)
    if not topics:
        log.warning("topic grouping gave up; falling back to runs")
        return group_by_runs(sections, target)
    if len(topics) >= len(sections):
        # One topic per heading is the structure this pass exists to
        # replace, so it is treated as a refusal rather than an answer.
        log.warning("grouping returned %d topics for %d sections, which "
                    "merges nothing; falling back to runs",
                    len(topics), len(sections))
        return group_by_runs(sections, target)
    log.info("grouped %d sections into %d topics", len(sections), len(topics))
    return topics


def _writing_prompt(topic: Topic, sections: list[dict],
                    covered: list[str] | None = None) -> str:
    parts = [f"Topic: {topic.title}", ""]
    if covered:
        # Topics are written one call at a time, so without this each one
        # starts from nothing and defines the subject again. Two consecutive
        # topics of the economics lecture both opened by defining
        # globalisation, in almost the same words.
        parts.append(
            "Earlier topics in this document have already covered: "
            + "; ".join(covered)
            + ". Do not define or re-explain those. Refer to them in passing "
            "where you need them and move on.")
    notes = [str(sections[i].get("summary") or "").strip()
             for i in topic.sections]
    parts.append("Notes written from the lecture:\n\n"
                 + "\n\n".join(n for n in notes if n))

    if topic.formulas:
        parts.append("Formulas recovered for this topic. Reproduce each one "
                     "exactly, in the sentence where it belongs:\n"
                     + "\n".join(f"- $${f}$$" for f in topic.formulas))
    if topic.definitions:
        parts.append("Definitions given:\n"
                     + "\n".join(f"- {d}" for d in topic.definitions))
    parts.append("Write this topic now.")
    return "\n\n".join(parts)


def gather(topic: Topic, sections: list[dict]) -> Topic:
    """Collect the material belonging to a topic's member sections."""
    from lecturelens.latex_quality import readable_formulas

    seen_formula, seen_hint, seen_definition = set(), set(), set()
    for index in topic.sections:
        section = sections[index]
        for item in readable_formulas(section.get("equations") or []):
            latex = str(item.get("content") or "").strip()
            if latex and latex not in seen_formula:
                seen_formula.add(latex)
                topic.formulas.append(latex)
        for hint in section.get("exam_hints") or []:
            key = str(hint).strip().lower()
            if key and key not in seen_hint:
                seen_hint.add(key)
                topic.hints.append(str(hint).strip())
        for definition in section.get("definitions") or []:
            key = str(definition).strip().lower()
            if key and key not in seen_definition:
                seen_definition.add(key)
                topic.definitions.append(str(definition).strip())
        topic.figures.extend(section.get("diagrams") or [])
    topic.start = float(sections[topic.sections[0]].get("start") or 0.0)
    return topic


def _joined_notes(topic: Topic, sections: list[dict]) -> str:
    """The member sections' notes, unchanged - the fallback body."""
    return "\n\n".join(
        str(sections[i].get("summary") or "").strip()
        for i in topic.sections
        if str(sections[i].get("summary") or "").strip()
    )


def write_topic(topic: Topic, sections: list[dict], config,
                covered: list[str] | None = None) -> Topic:
    """Fill in a topic's prose, condensing its sections into one treatment."""
    from lecturelens.experts.notes import strip_preamble
    from lecturelens.repair import restore_partial_dates

    gather(topic, sections)
    fallback = _joined_notes(topic, sections)

    if config is None:
        topic.body = fallback
        return topic

    from lecturelens.llm_client import complete

    try:
        reply = complete(_writing_prompt(topic, sections, covered),
                         system=WRITING_SYSTEM, config=config)
    except Exception as exc:
        log.warning("topic %r could not be condensed (%s); keeping the "
                    "section notes as written", topic.title, exc)
        topic.body = fallback
        return topic

    body = strip_preamble(reply or "").strip()
    # A near-empty answer means the call went wrong, and an empty topic is a
    # hole in the document. The uncondensed notes are long but they are true.
    if len(body.split()) < 20:
        log.warning("topic %r came back with %d words; keeping the section "
                    "notes", topic.title, len(body.split()))
        topic.body = fallback
        return topic

    # The same repair the section notes get: the prompt rule against
    # completing a partial date is a request, and it has been ignored before.
    body, restored = restore_partial_dates(body, fallback)
    if restored:
        log.info("topic %r: restored %s to the lecture's own wording",
                 topic.title, ", ".join(restored))
    topic.body = body
    return topic


def build_topics(sections: list[dict], config) -> list[Topic]:
    """The whole reorganisation: group, then write each topic."""
    topics = plan_topics(sections, config)
    written: list[Topic] = []
    for topic in topics:
        written.append(write_topic(topic, sections, config,
                                   covered=[t.title for t in written]))
    return written
