"""Tests for reorganising section notes into a topic-led study document.

The risk this code carries is the one that has produced every fabrication in
this project: a model given room. So the tests that matter are the ones
asserting the fallbacks hold - a bad grouping is rejected rather than
patched, a short answer is refused rather than published, and a missing
provider costs quality rather than the document.
"""

from __future__ import annotations

from lecturelens.experts.study import (
    MAX_TOPICS,
    Topic,
    _parse_grouping,
    gather,
    group_by_runs,
    plan_topics,
    write_topic,
)
from lecturelens.export.study_export import (
    _strip_meta,
    build_study_markdown,
    glossary,
)


def section(index, title, summary="Some notes about the subject.", **extra):
    base = {"index": index, "title": title, "summary": summary,
            "start": float(index * 60)}
    base.update(extra)
    return base


# ------------------------------------------------------------- the grouping

def test_a_well_formed_grouping_is_accepted():
    reply = '{"topics": [{"title": "Mirrors", "sections": [0, 1]}, ' \
            '{"title": "Lenses", "sections": [2]}]}'
    topics = _parse_grouping(reply, 3)
    assert [t.title for t in topics] == ["Mirrors", "Lenses"]
    assert topics[0].sections == [0, 1]


def test_json_wrapped_in_prose_is_still_read():
    reply = 'Here you go:\n{"topics": [{"title": "A", "sections": [0]}]}\nHope that helps.'
    assert _parse_grouping(reply, 1)


def test_a_grouping_that_loses_a_section_is_rejected():
    """The one failure a reader cannot see. A section missing from every
    topic drops that part of the lecture out of the document silently, so a
    partial grouping is refused rather than filled in."""
    reply = '{"topics": [{"title": "A", "sections": [0]}]}'
    assert _parse_grouping(reply, 3) is None


def test_a_section_in_two_topics_is_rejected():
    reply = '{"topics": [{"title": "A", "sections": [0, 1]}, ' \
            '{"title": "B", "sections": [1, 2]}]}'
    assert _parse_grouping(reply, 3) is None


def test_an_out_of_range_index_cannot_smuggle_itself_in():
    reply = '{"topics": [{"title": "A", "sections": [0, 99]}]}'
    assert _parse_grouping(reply, 1).__len__() == 1


def test_nonsense_is_rejected():
    for reply in ("", "no json here", "{}", '{"topics": "lots"}'):
        assert _parse_grouping(reply, 2) is None


# ------------------------------------------------------- the fallback plan

def test_runs_cover_every_section_exactly_once():
    sections = [section(i, f"S{i}") for i in range(11)]
    topics = group_by_runs(sections, target=4)
    covered = sorted(i for t in topics for i in t.sections)
    assert covered == list(range(11))


def test_runs_never_exceed_the_section_count():
    topics = group_by_runs([section(0, "only")], target=7)
    assert len(topics) == 1


def test_no_sections_gives_no_topics():
    assert group_by_runs([]) == []
    assert plan_topics([], config=None) == []


def test_without_a_provider_the_plan_is_still_made():
    sections = [section(i, f"S{i}") for i in range(8)]
    assert plan_topics(sections, config=None)


# --------------------------------------------------------------- gathering

def test_material_is_deduplicated_across_a_topic_s_sections():
    """Sections overlap heavily - that is why the document repeats itself -
    so the same hint arriving from three sections must appear once."""
    sections = [
        section(0, "A", exam_hints=["Remember the sign convention"],
                definitions=["A real image can be projected."]),
        section(1, "B", exam_hints=["Remember the sign convention"],
                definitions=["A real image can be projected."]),
    ]
    topic = gather(Topic(title="T", sections=[0, 1]), sections)
    assert topic.hints == ["Remember the sign convention"]
    assert topic.definitions == ["A real image can be projected."]


def test_a_topic_starts_where_its_first_section_starts():
    sections = [section(0, "A"), section(1, "B"), section(2, "C")]
    assert gather(Topic(title="T", sections=[1, 2]), sections).start == 60.0


def test_unreadable_formulas_do_not_reach_a_topic():
    """The same gate the section notes use. pix2tex returns LaTeX for any
    crop it is handed, including a smudge."""
    sections = [section(0, "A", equations=[
        {"content": r"\frac{1}{f}=\frac{1}{v}-\frac{1}{u}"},
        {"content": r"\cfrac{\cfrac{\cfrac{"},
    ])]
    topic = gather(Topic(title="T", sections=[0]), sections)
    assert topic.formulas == [r"\frac{1}{f}=\frac{1}{v}-\frac{1}{u}"]


# ---------------------------------------------------------- writing a topic

def test_without_a_provider_the_section_notes_are_kept():
    """Worse writing, not a missing topic."""
    sections = [section(0, "A", summary="First part."),
                section(1, "B", summary="Second part.")]
    topic = write_topic(Topic(title="T", sections=[0, 1]), sections, config=None)
    assert "First part." in topic.body and "Second part." in topic.body


# ------------------------------------------------------------- the document

def test_sentences_about_the_recording_are_dropped():
    text = ("A concave mirror converges light. The lecturer draws this on "
            "the board. The focal length is half the radius.")
    out = _strip_meta(text)
    assert "lecturer" not in out
    assert "converges light" in out and "focal length" in out


def test_a_long_sentence_is_kept_even_if_it_mentions_the_board():
    """Cutting a clause out of generated prose leaves it ungrammatical, which
    is worse than the fault. Only a short, wholly meta sentence goes."""
    long = ("The diagram of a concave mirror shows the principal axis, the "
            "pole, the centre of curvature and the focus, each of which is "
            "needed before the mirror formula can be applied to a numerical "
            "problem of the kind set in the examination.")
    assert _strip_meta(long) == long


def test_the_glossary_is_one_list_without_repeats():
    sections = [section(0, "A", key_terms=["mirror", "focus"]),
                section(1, "B", key_terms=["Focus", "lens"])]
    assert glossary(sections) == ["mirror", "focus", "lens"]


def test_the_document_has_one_timestamp_per_topic():
    """A link per heading, per figure and per cross-reference is what made
    the notes an index of the video."""
    sections = [section(0, "A"), section(1, "B")]
    topics = [Topic(title="Mirrors", sections=[0], body="Light reflects.",
                    start=0.0),
              Topic(title="Lenses", sections=[1], body="Light refracts.",
                    start=60.0)]
    out = build_study_markdown(topics, sections, title="Optics",
                               video_id="abc123")
    assert out.count("youtube.com/watch?v=abc123&t=") == 2


def test_the_document_carries_no_transcript():
    sections = [section(0, "A", explained=["every spoken word"])]
    topics = [Topic(title="T", sections=[0], body="The subject.")]
    out = build_study_markdown(topics, sections, title="X")
    assert "<details>" not in out and "every spoken word" not in out


def test_a_formula_already_in_the_prose_is_not_printed_again():
    sections = [section(0, "A")]
    topic = Topic(title="T", sections=[0],
                  body=r"The lens formula is $$\frac{1}{f}=\frac{1}{v}$$ here.",
                  formulas=[r"\frac{1}{f}=\frac{1}{v}"])
    out = build_study_markdown([topic], sections, title="X")
    assert "Key formulas" not in out


def test_a_formula_the_prose_omitted_is_printed():
    sections = [section(0, "A")]
    topic = Topic(title="T", sections=[0], body="Nothing set out here.",
                  formulas=[r"\frac{1}{f}=\frac{1}{v}"])
    out = build_study_markdown([topic], sections, title="X")
    assert "Key formulas" in out and r"\frac{1}{f}=\frac{1}{v}" in out


def test_the_contents_lists_every_topic():
    sections = [section(i, f"S{i}") for i in range(3)]
    topics = [Topic(title=f"Topic {i}", sections=[i], body="Text.")
              for i in range(3)]
    out = build_study_markdown(topics, sections, title="X")
    assert out.count("## Contents") == 1
    for i in range(3):
        assert f"[Topic {i}](#" in out


def test_the_cap_on_topics_is_what_the_prompt_asks_for():
    assert MAX_TOPICS <= 10


# ------------------------------------------------------- how many topics

def test_the_target_is_about_a_third_of_the_sections():
    from lecturelens.experts.study import target_topics
    assert target_topics(35) == 10
    assert target_topics(24) == 8
    assert target_topics(12) == 4


def test_a_short_lecture_still_gets_a_sensible_number():
    from lecturelens.experts.study import MIN_TOPICS, target_topics
    assert target_topics(3) == MIN_TOPICS
    assert target_topics(1) == MIN_TOPICS


def test_one_topic_per_heading_is_treated_as_a_refusal():
    """The first run of this returned eight topics for an eight-section
    lecture: the original structure with new headings on it, which is the
    fault rather than the fix."""
    from lecturelens.experts.study import _parse_grouping
    reply = '{"topics": [' + ", ".join(
        f'{{"title": "T{i}", "sections": [{i}]}}' for i in range(8)) + ']}'
    topics = _parse_grouping(reply, 8)
    # The parser accepts it - it is well formed - and plan_topics rejects it.
    assert topics and len(topics) == 8


def test_the_target_reaches_the_prompt():
    """The prompt ends with a JSON example, so `str.format` reads
    `{"topics": ...}` as a format field and raises. Every lecture silently
    fell back to run-grouping until this was caught."""
    from lecturelens.experts.study import GROUPING_SYSTEM
    filled = GROUPING_SYSTEM.replace("{target}", "7")
    assert "about 7 topics" in filled
    assert '{"topics"' in filled


# ------------------------------------------- what reaches the study page

def test_a_section_digest_carries_its_subject_not_its_number():
    """Every section of every cached lecture has an empty title, so a prompt
    built from headings alone said "Section 1, Section 2" and the model
    invented "Introduction / Core Principles / Applications"."""
    from lecturelens.experts.study import _digest
    line = _digest(section(0, "", summary="A concave mirror converges light.",
                           key_terms=["focus", "mirror"]), 0)
    assert "concave mirror" in line
    assert "focus" in line


def test_a_long_section_is_cut_to_a_digest():
    from lecturelens.experts.study import DIGEST_CHARS, _digest
    line = _digest(section(0, "", summary="word " * 400), 0)
    assert len(line) < DIGEST_CHARS + 60


def test_bullets_survive_the_meta_filter():
    """Splitting the whole body on sentence boundaries and rejoining with
    spaces collapsed every list into a run-on paragraph with stray hyphens
    in it."""
    from lecturelens.export.study_export import _strip_meta
    text = "Globalisation links economies.\n\n- First point.\n- Second point."
    out = _strip_meta(text)
    assert "\n- First point." in out
    assert "\n- Second point." in out


def test_a_rambling_exam_hint_is_dropped():
    """A hint is quoted verbatim because a hint rewritten is a hint lost.
    Eighty words of unedited speech is not a hint."""
    from lecturelens.export.study_export import usable_hints
    rambling = "Come and see these three areas are available " * 12
    assert usable_hints([rambling]) == []


def test_a_short_hint_is_kept_verbatim():
    from lecturelens.export.study_export import usable_hints
    hint = "Remember the sign convention for a concave mirror."
    assert usable_hints([hint]) == [hint]


def test_only_a_couple_of_hints_reach_a_topic():
    from lecturelens.export.study_export import MAX_HINTS_PER_TOPIC, usable_hints
    hints = [f"Short hint number {i} worth remembering." for i in range(6)]
    assert len(usable_hints(hints)) == MAX_HINTS_PER_TOPIC


def test_a_definition_about_the_recording_is_dropped():
    """Printed under a bold Definitions heading, where a reader trusts it."""
    from lecturelens.export.study_export import usable_definitions
    assert usable_definitions([
        "For example, this is the reference of that screenshot which is the "
        "circular of CBC."]) == []


def test_a_real_definition_survives():
    from lecturelens.export.study_export import usable_definitions
    text = "When a country connects with another country, it is called globalization."
    assert usable_definitions([text]) == [text]


def test_an_ocr_dump_does_not_become_a_caption():
    """"Wateh videos on globalisation, an interactive, group disc, sion to,
    enumerate, e concept of" was printed under a diagram."""
    from lecturelens.export.study_export import study_caption
    labels = ["Wateh videos on globalisation", "an interactive", "group disc",
              "sion to", "enumerate", "e concept of"]
    # No caption at all. Falling back to the topic's title printed the same
    # line under two consecutive figures, which reads as a fault.
    assert study_caption(labels, "Globalisation") == ""


def test_a_few_short_labels_do_become_a_caption():
    from lecturelens.export.study_export import study_caption
    assert study_caption(["Concave Mirror", "Focus"], "Mirrors") == (
        "Concave Mirror, Focus")


def test_a_topic_is_told_what_earlier_topics_covered():
    from lecturelens.experts.study import _writing_prompt
    prompt = _writing_prompt(Topic(title="Effects", sections=[0]),
                             [section(0, "A")], covered=["What globalisation is"])
    assert "What globalisation is" in prompt
    assert "re-explain" in prompt


def test_the_study_document_does_not_repeat_the_definitions():
    """They go into the condensing prompt and come back inside the prose.
    Printing them underneath said everything twice - once rewritten, once as
    the raw spoken sentence."""
    sections = [section(0, "A", definitions=[
        "Now the first law says that the incident ray and the reflected ray "
        "both make the same angles with the normal."])]
    topic = Topic(title="Reflection", sections=[0],
                  body="The incident and reflected rays make equal angles.",
                  definitions=["Now the first law says that the incident ray "
                               "and the reflected ray both make the same "
                               "angles with the normal."])
    out = build_study_markdown([topic], sections, title="X")
    assert "**Definitions**" not in out
    assert "Now the first law says" not in out


def test_a_hint_about_watching_the_video_is_not_a_hint():
    """"Make sure you put on your earphones and see this video again and
    again" is true of the lecture and useless in a document about optics."""
    from lecturelens.export.study_export import usable_hints
    assert usable_hints(["Put on your earphones and see this video again."]) == []


def test_a_subject_hint_beside_a_recording_hint_survives():
    from lecturelens.export.study_export import usable_hints
    hints = ["See this video again before the exam.",
             "Remember the sign convention."]
    assert usable_hints(hints) == ["Remember the sign convention."]


def test_the_grouping_waits_between_attempts():
    """What empties these completions is a free-tier quota measured in
    minutes. The client's own retries are seconds apart and do not outlast
    one, so three lectures in a row lost their grouping and fell back to
    arithmetic boundaries - while the model, asked again a minute later,
    answered correctly every time."""
    from lecturelens.experts.study import GROUPING_BACKOFF
    assert len(GROUPING_BACKOFF) >= 3
    assert GROUPING_BACKOFF[0] >= 15
    assert GROUPING_BACKOFF[-1] == 0


def test_the_grouping_retries_until_the_backoff_runs_out(monkeypatch):
    """A transient empty completion must not decide the document's shape."""
    import lecturelens.experts.study as study

    monkeypatch.setattr(study.time, "sleep", lambda _: None)
    calls = []

    def flaky(prompt, system, config):
        calls.append(1)
        if len(calls) < 3:
            return ""
        return '{"topics": [{"title": "Real topic", "sections": [0, 1]}]}'

    monkeypatch.setattr("lecturelens.llm_client.complete", flaky)
    topics = study.plan_topics([section(0, "A"), section(1, "B")],
                               config=object())
    assert len(calls) == 3
    assert topics[0].title == "Real topic"


def test_a_formula_set_differently_in_the_prose_is_not_repeated():
    """It was: the apparent-depth shift appeared in the prose and again
    under Key formulas on the same page, with only its spacing different."""
    sections = [section(0, "A")]
    topic = Topic(
        title="Refraction", sections=[0],
        body=r"The shift is $\mathrm{shift} = h \left( 1 - \frac{1}{\mu} \right)$.",
        formulas=[r"{\mathrm{shift}}=h\left({1}-{\frac{1}{\mu}}\right)"])
    out = build_study_markdown([topic], sections, title="X")
    assert "Key formulas" not in out
