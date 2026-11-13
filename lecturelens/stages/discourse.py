"""Phase 4 stage: tag every transcript sentence with its discourse class.

This is the second gating network. Where the board router decides which expert
*reads* a region, this one decides what a sentence is *for*, which is what lets
the notes separate "what was explained" from "what to remember for the exam",
and lets the off-topic filter drop the sponsor read instead of summarising it
as physics.

The stage does three things the later phases rely on:

- tags every sentence, so nothing is silently dropped
- marks the off-topic ones, so Phase 6 can exclude them from summarisation
- marks the exam hints, so Phase 6 can surface them

Filtering is recorded, not applied. A sentence the router calls off-topic is
flagged and kept, because the router is wrong often enough that destroying its
input would be irreversible, and because the fusion layer still needs the
timeline intact - a dropped sentence is a hole in the word-level timing that
everything downstream is aligned against.
"""

from __future__ import annotations

import logging

from lecturelens.schema import Sentence

log = logging.getLogger(__name__)


def stage_transcript_route(ctx) -> dict:
    """Classify each cleaned sentence; summarise per section."""
    if ctx.cache.has("transcript_route"):
        log.info("transcript_route: using cached result")
        return ctx.cache.load("transcript_route")

    from lecturelens.routers.transcript_router import build_transcript_router
    from lecturelens.stages.audio import stage_clean

    cleaned = ctx.results.get("clean") or stage_clean(ctx)
    sentences = [Sentence.from_dict(s) for s in cleaned["sentences"]]
    if not sentences:
        return {"sentences": [], "stats": {"sentences": 0}}

    try:
        router = build_transcript_router(ctx.config, device=ctx.device)
    except FileNotFoundError as exc:
        # No trained checkpoint: say so and leave the stage unbuilt for this
        # run rather than inventing labels.
        log.warning("transcript_route: %s", exc)
        return {"sentences": [], "stats": {"sentences": 0, "trained": False},
                "error": str(exc)}

    decisions = router.predict_batch([s.text for s in sentences])

    background = ctx.config.get("transcript_router.background_label", "explanation")
    tagged: list[dict] = []
    for sentence, decision in zip(sentences, decisions):
        tagged.append({
            "index": sentence.index,
            "start": sentence.start,
            "end": sentence.end,
            "text": sentence.text,
            **decision.to_dict(),
            "off_topic": decision.label == "off_topic",
            "exam_hint": decision.label == "exam_hint",
        })

    counts: dict[str, int] = {}
    for row in tagged:
        counts[row["label"]] = counts.get(row["label"], 0) + 1

    stats = {
        "sentences": len(tagged),
        "router": router.name,
        "label_counts": counts,
        "off_topic": sum(1 for r in tagged if r["off_topic"]),
        "exam_hints": sum(1 for r in tagged if r["exam_hint"]),
        "ambiguous": sum(1 for r in tagged if r["ambiguous"]),
        "background_label": background,
        "mean_confidence": round(
            sum(r["confidence"] for r in tagged) / len(tagged), 4
        ),
    }
    log.info(
        "transcript_route: %d sentence(s) tagged via %s -> %s "
        "(%d off-topic, %d exam hint(s), %d low confidence)",
        stats["sentences"], router.name, counts,
        stats["off_topic"], stats["exam_hints"], stats["ambiguous"],
    )

    result = {"sentences": tagged, "stats": stats}
    ctx.cache.save("transcript_route", result)
    return result
