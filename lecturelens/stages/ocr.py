"""Phase 3 stages: board_route -> ocr -> ocr_correct.

The router decides which expert reads each board, the chosen expert reads it,
and the correction stage repairs the result using what the lecturer said at that
moment. Keeping them as three stages rather than one means each is cached and
measurable on its own - routing accuracy and OCR error rate are different
questions with different fixes.
"""

from __future__ import annotations

import logging

from lecturelens.experts.diagram import DiagramExpert
from lecturelens.experts.ocr_equation import EquationExpert
from lecturelens.experts.ocr_handwriting import HandwritingExpert
from lecturelens.experts.ocr_printed import PrintedTextExpert
from lecturelens.nlp.keywords import extract_keywords
from lecturelens.nlp.ocr_correction import correct_board_text
from lecturelens.routers.board_router import RoutingDecision, build_router
from lecturelens.schema import Sentence

log = logging.getLogger(__name__)


def _boards(ctx) -> list[dict]:
    from lecturelens.stages.vision import stage_board_preprocess

    data = ctx.results.get("board_preprocess") or stage_board_preprocess(ctx)
    return data.get("boards", [])


def stage_board_route(ctx) -> dict:
    """Classify every board image into printed / handwriting / equation / diagram."""
    if ctx.cache.has("board_route"):
        log.info("board_route: using cached result")
        return ctx.cache.load("board_route")

    boards = _boards(ctx)
    if not boards:
        return {"routes": [], "stats": {"boards": 0}}

    router = build_router(ctx.config, device=ctx.device)
    routes: list[dict] = []
    for board in boards:
        decision = router.predict(board["path"])
        routes.append({
            "index": board["index"],
            "timestamp": board["timestamp"],
            "path": board["path"],
            **decision.to_dict(),
        })

    counts: dict[str, int] = {}
    for route in routes:
        counts[route["label"]] = counts.get(route["label"], 0) + 1
    ambiguous = sum(1 for r in routes if r["ambiguous"])

    stats = {
        "boards": len(routes),
        "router": router.name,
        "label_counts": counts,
        "ambiguous": ambiguous,
        "mean_confidence": round(
            sum(r["confidence"] for r in routes) / len(routes), 4
        ),
    }
    log.info("board_route: %s (%d ambiguous) via %s", counts, ambiguous, router.name)
    result = {"routes": routes, "stats": stats}
    ctx.cache.save("board_route", result)
    return result


def _experts(ctx) -> dict:
    """One expert per label, constructed lazily on first use."""
    config, device = ctx.config, ctx.device
    return {
        "printed": lambda: PrintedTextExpert(
            lang=config.get("ocr.printed.lang", "en"),
            use_angle_cls=config.get("ocr.printed.use_angle_cls", True),
            min_confidence=config.get("ocr.printed.min_confidence", 0.5),
            device=device,
            enable_mkldnn=config.get("ocr.printed.enable_mkldnn", False),
        ),
        "handwriting": lambda: HandwritingExpert.from_config(config, device=device),
        "equation": lambda: EquationExpert(
            device=device,
            min_confidence=config.get("ocr.equation.min_confidence", 0.4),
        ),
        "diagram": lambda: DiagramExpert(
            caption=config.get("ocr.diagram.caption", True), device=device
        ),
    }


def stage_ocr(ctx) -> dict:
    """Run the routed expert on each board.

    When the router was not confident, the runner-up expert is run too and the
    more confident reading wins. That costs time only on the frames the router
    itself flagged, and stops one bad routing decision from losing a board
    entirely.
    """
    if ctx.cache.has("ocr"):
        log.info("ocr: using cached result")
        return ctx.cache.load("ocr")

    routes = (ctx.results.get("board_route") or stage_board_route(ctx))["routes"]
    if not routes:
        return {"readings": [], "stats": {"boards": 0}}

    factories = _experts(ctx)
    built: dict[str, object] = {}

    def expert(label: str):
        if label not in built:
            built[label] = factories[label]()
        return built[label]

    hedge = ctx.config.get("ocr.hedge_when_ambiguous", True)
    readings: list[dict] = []

    for route in routes:
        decision = RoutingDecision.from_dict(
            {k: route[k] for k in ("label", "confidence", "scores", "router", "ambiguous")}
        )
        board = {"path": route["path"], "timestamp": route["timestamp"],
                 "index": route["index"]}

        attempts = [decision.label]
        if hedge and decision.ambiguous and decision.runners_up:
            attempts.append(decision.runners_up[0])

        outputs = []
        for label in attempts:
            try:
                outputs.append((label, expert(label).process(board)))
            except Exception as exc:
                log.warning("%s expert failed on board %s: %s",
                            label, route["index"], exc)

        if not outputs:
            continue

        # Prefer the reading that actually returned content; break ties on
        # confidence. An empty high-confidence result is worse than useless.
        def quality(pair):
            _, output = pair
            content = output.content
            length = len(content if isinstance(content, str) else str(content))
            return (length > 0, output.confidence)

        chosen_label, chosen = max(outputs, key=quality)
        readings.append({
            "index": route["index"],
            "timestamp": route["timestamp"],
            "routed_label": decision.label,
            "used_label": chosen_label,
            "hedged": len(outputs) > 1,
            **chosen.to_dict(),
        })

    stats = {
        "boards": len(readings),
        "hedged": sum(1 for r in readings if r["hedged"]),
        "overridden": sum(1 for r in readings if r["used_label"] != r["routed_label"]),
        "empty": sum(1 for r in readings if not r["content"]),
        "mean_confidence": round(
            sum(r["confidence"] for r in readings) / len(readings), 4
        ) if readings else 0.0,
    }
    log.info(
        "ocr: %d boards read (%d hedged, %d re-routed, %d empty)",
        stats["boards"], stats["hedged"], stats["overridden"], stats["empty"],
    )
    result = {"readings": readings, "stats": stats}
    ctx.cache.save("ocr", result)
    return result


def stage_ocr_correct(ctx) -> dict:
    """Repair OCR using the words the lecturer spoke near each frame."""
    if ctx.cache.has("ocr_correct"):
        log.info("ocr_correct: using cached result")
        return ctx.cache.load("ocr_correct")

    readings = (ctx.results.get("ocr") or stage_ocr(ctx))["readings"]
    if not readings:
        return {"readings": [], "stats": {"boards": 0}}

    if not ctx.config.get("ocr_correction.enabled", True):
        log.info("ocr_correct: disabled in config")
        return {"readings": readings, "stats": {"boards": len(readings),
                                                "enabled": False}}

    from lecturelens.stages.audio import stage_clean

    cleaned = ctx.results.get("clean") or stage_clean(ctx)
    sentences = [Sentence.from_dict(s) for s in cleaned["sentences"]]

    # Lecture-wide key terms: a term defined early is often written on the board
    # much later, outside any local transcript window.
    transcript = " ".join(s.text for s in sentences)
    keywords = [
        phrase for phrase, _ in extract_keywords(
            transcript,
            top_n=ctx.config.get("ocr_correction.keybert_top_n", 30),
            model_name=ctx.config.get("notes.keybert_model"),
            device=ctx.device,
        )
    ]
    log.info("ocr_correct: %d lecture key terms", len(keywords))

    corrected: list[dict] = []
    total_changes = 0
    for reading in readings:
        content = reading["content"]
        if not isinstance(content, str) or not content.strip():
            corrected.append({**reading, "correction": None})
            continue

        result = correct_board_text(
            content, sentences, reading["timestamp"], ctx.config, keywords=keywords
        )
        total_changes += result.changed
        corrected.append({
            **reading,
            "content_raw": content,
            "content": result.text,
            "correction": result.to_dict(),
        })

    stats = {
        "boards": len(corrected),
        "tokens_corrected": total_changes,
        "boards_changed": sum(
            1 for r in corrected if r.get("correction") and r["correction"]["changed"]
        ),
        "keywords": len(keywords),
    }
    log.info(
        "ocr_correct: %d token(s) fixed across %d board(s)",
        total_changes, stats["boards_changed"],
    )
    result = {"readings": corrected, "stats": stats, "keywords": keywords}
    ctx.cache.save("ocr_correct", result)
    return result
