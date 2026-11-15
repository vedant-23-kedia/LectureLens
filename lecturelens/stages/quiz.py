"""Phase 6 stage: build the quiz.

The answer pool is lecture-wide on purpose. A distractor drawn only from the
same section is often the term sitting next to the answer on the same slide,
which makes the question either trivial or unfair; drawing from the whole
lecture gives options that are plausibly confusable with the answer because
they belong to the same subject.
"""

from __future__ import annotations

import logging

log = logging.getLogger(__name__)


def _sections(ctx) -> list[dict]:
    from lecturelens.stages.notes import stage_notes

    data = ctx.results.get("notes") or stage_notes(ctx)
    return data.get("sections", [])


def _fused(ctx) -> list[dict]:
    from lecturelens.stages.fusion import stage_fuse

    data = ctx.results.get("fuse") or stage_fuse(ctx)
    return data.get("sections", [])


def _embedder(ctx):
    """The sentence encoder used to score distractor plausibility."""
    name = ctx.config.get(
        "quiz.distractor_model", "sentence-transformers/all-MiniLM-L6-v2"
    )
    try:
        from sentence_transformers import SentenceTransformer

        log.info("loading distractor embedder %s", name)
        return SentenceTransformer(name, device=ctx.device)
    except Exception as exc:
        log.warning("could not load %s (%s); quiz will have no distractors", name, exc)
        return None


def stage_quiz(ctx) -> dict:
    """Generate MCQs across Bloom's levels for every section."""
    if ctx.cache.has("quiz"):
        log.info("quiz: using cached result")
        return ctx.cache.load("quiz")

    from lecturelens.experts.quiz import QuizExpert

    notes = {n["index"]: n for n in _sections(ctx)}
    fused = _fused(ctx)
    if not fused:
        return {"questions": [], "stats": {"questions": 0}}

    generator = ctx.config.get("quiz.generator", "template")
    if generator == "llm":
        # Same honesty as the notes stage: no provider is configured, so say
        # which generator actually ran rather than labelling template output
        # as an LLM's.
        log.info("quiz.generator=llm but no provider is available; using templates")
        generator = "template"

    low, high = ctx.config.get("quiz.distractor_similarity_range", [0.4, 0.8])
    expert = QuizExpert(
        generator=generator,
        t5_model=ctx.config.get("quiz.t5_model", "valhalla/t5-base-qg-hl"),
        per_section=ctx.config.get("quiz.questions_per_section", 2),
        distractors=ctx.config.get("quiz.num_distractors", 3),
        similarity_range=(float(low), float(high)),
        device=ctx.device,
        embedder=_embedder(ctx),
    )

    # The pool every distractor is drawn from: every key term in the lecture.
    pool: list[str] = []
    for note in notes.values():
        for term in note.get("key_terms") or []:
            if term not in pool:
                pool.append(term)

    questions: list[dict] = []
    for section in fused:
        note = notes.get(section["index"], {})
        output = expert.process({
            "section": section,
            "key_terms": note.get("key_terms") or [],
            "pool": pool,
        })
        questions.extend(output.content)

    by_bloom: dict[str, int] = {}
    by_generator: dict[str, int] = {}
    for question in questions:
        by_bloom[question["bloom"]] = by_bloom.get(question["bloom"], 0) + 1
        by_generator[question["generator"]] = by_generator.get(
            question["generator"], 0) + 1

    stats = {
        "questions": len(questions),
        "sections": len(fused),
        "pool_size": len(pool),
        "by_bloom": by_bloom,
        "by_generator": by_generator,
        "sections_without_questions": sum(
            1 for s in fused
            if not any(q["section"] == s["index"] for q in questions)
        ),
    }
    log.info(
        "quiz: %d question(s) across %d section(s) %s via %s; "
        "%d section(s) produced none",
        stats["questions"], stats["sections"], by_bloom, by_generator,
        stats["sections_without_questions"],
    )

    result = {"questions": questions, "stats": stats}
    ctx.cache.save("quiz", result)
    return result
