"""Phase 6 stage: turn fused sections into section notes.

Thin by design. The expert does the work per section; this stage decides which
summariser to use, supplies key terms, and caches the result so the exporters
and the app read one artefact rather than recomputing.
"""

from __future__ import annotations

import logging

log = logging.getLogger(__name__)


def _fused_sections(ctx) -> list[dict]:
    from lecturelens.stages.fusion import stage_fuse

    data = ctx.results.get("fuse") or stage_fuse(ctx)
    return data.get("sections", [])


def stage_notes(ctx) -> dict:
    """Summarise every section and attach its key terms."""
    if ctx.cache.has("notes"):
        log.info("notes: using cached result")
        return ctx.cache.load("notes")

    from lecturelens.experts.notes import NotesExpert, find_boilerplate
    from lecturelens.nlp.keywords import extract_keywords

    sections = _fused_sections(ctx)
    if not sections:
        return {"sections": [], "stats": {"sections": 0}}

    # Boilerplate is found across the whole lecture, not per section: a line
    # is a watermark because it recurs on most boards, which a single section
    # cannot see.
    boilerplate = find_boilerplate(
        sections, min_share=ctx.config.get("notes.boilerplate_share", 0.4)
    )
    if boilerplate:
        log.info("notes: ignoring %d recurring board line(s) as boilerplate: %s",
                 len(boilerplate), sorted(boilerplate)[:3])

    summariser = ctx.config.get("notes.summarizer", "textrank")
    expert = NotesExpert(
        summariser=summariser,
        sentences=ctx.config.get("notes.max_summary_sentences", 3),
        device=ctx.device,
        bart_model=ctx.config.get("notes.bart_model", "facebook/bart-large-cnn"),
        min_board_confidence=ctx.config.get("notes.min_board_confidence", 0.35),
        config=ctx.config,
        boilerplate=boilerplate,
        min_board_words=ctx.config.get("notes.min_board_words", 2),
    )

    top_n = ctx.config.get("notes.keywords_per_section", 6)
    include_board = ctx.config.get("notes.include_board", True)
    written: list[dict] = []
    for section in sections:
        output = expert.process(section)
        notes = output.content

        # Key terms come from the spoken text *and* the board together: a term
        # the lecturer only wrote and never said is still a key term, and one
        # they only said is too.
        material = " ".join(filter(None, [
            " ".join(notes["explained"]),
            " ".join(str(i["content"]) for i in notes["board_text"])
            if include_board else "",
        ])).strip()
        if material:
            notes["key_terms"] = [
                phrase for phrase, _ in extract_keywords(
                    material, top_n=top_n,
                    model_name=ctx.config.get("notes.keybert_model"),
                    device=ctx.device,
                )
            ]
        written.append(notes)

    used = {}
    for notes in written:
        used[notes["summariser"]] = used.get(notes["summariser"], 0) + 1

    stats = {
        "sections": len(written),
        "requested_summariser": summariser,
        "summarisers_used": used,
        "sections_with_board": sum(
            1 for n in written if n["board_text"] or n["equations"] or n["diagrams"]
        ),
        "equations": sum(len(n["equations"]) for n in written),
        "diagrams": sum(len(n["diagrams"]) for n in written),
        "exam_hints": sum(len(n["exam_hints"]) for n in written),
        "definitions": sum(len(n["definitions"]) for n in written),
        "off_topic_dropped": sum(n["meta"]["off_topic_dropped"] for n in written),
        "empty_summaries": sum(1 for n in written if not n["summary"]),
        # Figures asserted by the summariser that the lecture never
        # gave it. Zero is the expected reading; anything else is a
        # fabrication worth seeing rather than averaging away.
        "ungrounded_numbers": sum(
            len(n["meta"].get("ungrounded_numbers") or []) for n in written),
    }
    log.info(
        "notes: %d section(s) via %s; %d equation(s), %d diagram(s), "
        "%d exam hint(s), %d off-topic sentence(s) dropped",
        stats["sections"], used, stats["equations"], stats["diagrams"],
        stats["exam_hints"], stats["off_topic_dropped"],
    )

    result = {"sections": written, "stats": stats}
    ctx.cache.save("notes", result)
    return result
