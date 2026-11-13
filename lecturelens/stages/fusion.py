"""Phase 5 stages: align -> fuse.

Two stages rather than one, for the same reason Phase 3 is three: they answer
different questions and fail in different ways. Alignment is about time and is
cheap to recompute; fusion is about trust and depends on every earlier stage.
Keeping them apart means a bad alignment can be seen as a bad alignment rather
than as "the notes look wrong".
"""

from __future__ import annotations

import logging

log = logging.getLogger(__name__)


def _sections(ctx) -> list[dict]:
    from lecturelens.stages.audio import stage_segment

    data = ctx.results.get("segment") or stage_segment(ctx)
    return data.get("sections", [])


def _boards(ctx) -> list[dict]:
    from lecturelens.stages.ocr import stage_ocr_correct

    data = ctx.results.get("ocr_correct") or stage_ocr_correct(ctx)
    return data.get("readings", [])


def _tagged_sentences(ctx) -> list[dict]:
    """Phase 4's sentences, or Phase 1's if the router is not trained yet."""
    from lecturelens.stages.discourse import stage_transcript_route

    data = ctx.results.get("transcript_route") or stage_transcript_route(ctx)
    if data.get("sentences"):
        return data["sentences"]

    from lecturelens.stages.audio import stage_clean

    log.warning("fuse: no discourse labels; falling back to untagged sentences")
    return (ctx.results.get("clean") or stage_clean(ctx)).get("sentences", [])


def stage_align(ctx) -> dict:
    """Attach board states to the sections their visible span overlaps."""
    if ctx.cache.has("align"):
        log.info("align: using cached result")
        return ctx.cache.load("align")

    from lecturelens.fusion.aligner import align, coverage

    sections = _sections(ctx)
    boards = _boards(ctx)
    if not sections:
        return {"alignment": {"attachments": []}, "stats": {"sections": 0}}

    tolerance = ctx.config.get("fusion.align_tolerance_seconds", 15.0)
    result = align(
        sections, boards, tolerance=tolerance,
        max_lookback=ctx.config.get("fusion.board_max_lookback_seconds", 60.0),
    )
    stats = coverage(result, sections, boards)
    stats["tolerance_seconds"] = tolerance

    payload = {"alignment": result.to_dict(), "stats": stats}
    ctx.cache.save("align", payload)
    return payload


def stage_fuse(ctx) -> dict:
    """Resolve cross-modal references and merge each section's two modalities."""
    if ctx.cache.has("fuse"):
        log.info("fuse: using cached result")
        return ctx.cache.load("fuse")

    from lecturelens.fusion.aligner import Attachment, AlignmentResult
    from lecturelens.fusion.fusion import fuse
    from lecturelens.nlp.cross_modal_refs import resolve_from_config
    from lecturelens.schema import Sentence

    sections = _sections(ctx)
    boards = _boards(ctx)
    sentences = _tagged_sentences(ctx)
    if not sections:
        return {"sections": [], "stats": {"sections": 0}}

    aligned = ctx.results.get("align") or stage_align(ctx)
    alignment = AlignmentResult(
        attachments=[
            Attachment(**a) for a in aligned["alignment"].get("attachments", [])
        ],
        unattached_boards=aligned["alignment"].get("unattached_boards", []),
        empty_sections=aligned["alignment"].get("empty_sections", []),
    )

    resolutions = resolve_from_config(
        [Sentence.from_dict({k: v for k, v in s.items()
                             if k in ("text", "start", "end", "index")})
         for s in sentences],
        boards, ctx.config,
    )

    fused = fuse(
        sections, boards, sentences, alignment, resolutions,
        confidence_floor=ctx.config.get("fusion.ocr_confidence_floor", 0.45),
        support_window=ctx.config.get("fusion.support_window_seconds", 60.0),
        support_floor=ctx.config.get("fusion.transcript_support_floor", 0.4),
        min_overlap_fraction=ctx.config.get("fusion.min_overlap_fraction", 0.25),
    )

    resolved = [r for r in resolutions if r.resolved]
    stats = {
        "sections": len(fused),
        "board_items": sum(len(s.board_items) for s in fused),
        "board_items_needing_transcript": sum(
            s.stats["board_items_needing_transcript"] for s in fused
        ),
        "mentions": len(resolutions),
        "resolved_references": len(resolved),
        "resolution_rate": round(len(resolved) / max(1, len(resolutions)), 4),
        "typed_mentions": sum(1 for r in resolutions if r.mention.kind == "typed"),
        "sections_with_board": sum(1 for s in fused if s.board_items),
        "exam_hints": sum(s.stats["exam_hints"] for s in fused),
        "off_topic_sentences": sum(s.stats["off_topic_sentences"] for s in fused),
    }
    log.info(
        "fuse: %d section(s), %d board item(s) (%d need transcript support), "
        "%d/%d deictic mention(s) resolved",
        stats["sections"], stats["board_items"],
        stats["board_items_needing_transcript"],
        stats["resolved_references"], stats["mentions"],
    )

    payload = {
        "sections": [s.to_dict() for s in fused],
        "references": [r.to_dict() for r in resolutions],
        "stats": stats,
    }
    ctx.cache.save("fuse", payload)
    return payload
