"""Phase 3 stages: board_route -> ocr -> ocr_correct.

The router decides which expert reads each piece of board, the chosen expert
reads it, and the correction stage repairs the result using what the lecturer
said at that moment. Keeping them as three stages rather than one means each is
cached and measurable on its own - routing accuracy and OCR error rate are
different questions with different fixes.

**The unit of work is a region, not a frame.** Routing a whole board assumes a
board holds one kind of content, which is false for every real lecture: the
reference handwriting lecture has a handwritten derivation on the left and a
printed-style formula table on the right, under one heading. Reading that frame
as one image gave TrOCR hallucinated prose and pix2tex a degenerate repeating
string, because neither model is a detector - TrOCR recognises one line and
pix2tex one equation. vision/regions.py does the detection; these stages then
route and read each region on its own.

A frame-level roll-up is still produced, so the fusion layer can work at
whichever granularity suits it and the frame-level evaluation keeps working.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

from lecturelens import gpu
from lecturelens.experts.diagram import DiagramExpert
from lecturelens.experts.ocr_equation import EquationExpert
from lecturelens.experts.ocr_handwriting import HandwritingExpert
from lecturelens.experts.ocr_printed import PrintedTextExpert
from lecturelens.nlp.keywords import extract_keywords
from lecturelens.nlp.ocr_correction import correct_board_text
from lecturelens.routers.board_router import RoutingDecision, build_router
from lecturelens.schema import Sentence
from lecturelens.vision.regions import Region, regions_from_config

log = logging.getLogger(__name__)


def _boards(ctx) -> list[dict]:
    from lecturelens.stages.vision import stage_board_preprocess

    data = ctx.results.get("board_preprocess") or stage_board_preprocess(ctx)
    return data.get("boards", [])


def _crop_dir(ctx) -> Path:
    path = Path(ctx.cache.dir) / "regions"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _rollup(labels_and_weights: list[tuple[str, float]]) -> tuple[str, float]:
    """The frame's dominant label, weighted by how much board each region covers.

    Area weighting rather than a plain vote: a slide with one big figure and
    four tiny captions is a diagram slide, and counting regions would call it
    text.
    """
    if not labels_and_weights:
        return "", 0.0
    totals: dict[str, float] = {}
    for label, weight in labels_and_weights:
        totals[label] = totals.get(label, 0.0) + weight
    total = sum(totals.values()) or 1.0
    best = max(totals, key=totals.get)
    return best, round(totals[best] / total, 4)


def stage_board_route(ctx) -> dict:
    """Split each board into regions and classify every region.

    Both granularities are recorded: `regions` carries a decision per region,
    `label` stays the whole-frame prediction, and `rollup_label` is the
    area-weighted majority of the regions. Keeping the whole-frame prediction
    means the two can be scored against the same gold labels, which is the only
    way to show that region-level routing is actually an improvement rather than
    just a bigger pile of output.
    """
    if ctx.cache.has("board_route"):
        log.info("board_route: using cached result")
        return ctx.cache.load("board_route")

    import cv2

    boards = _boards(ctx)
    if not boards:
        return {"routes": [], "stats": {"boards": 0}}

    router = build_router(ctx.config, device=ctx.device)
    use_regions = ctx.config.get("board_regions.enabled", True)
    save_crops = ctx.config.get("board_regions.save_crops", True)
    crop_dir = _crop_dir(ctx) if save_crops else None

    routes: list[dict] = []
    region_total = 0
    for board in boards:
        image = cv2.imread(str(board["path"]))
        if image is None:
            log.warning("board_route: cannot read %s", board["path"])
            continue

        frame_decision = router.predict(board["path"])

        regions: list[Region] = (
            regions_from_config(image, ctx.config) if use_regions else []
        )
        region_rows: list[dict] = []
        for region in regions:
            crop = region.crop(image)
            if crop.size == 0:
                continue
            crop_path = None
            if crop_dir is not None:
                crop_path = crop_dir / f"board_{board['index']:03d}_r{region.order:02d}.png"
                cv2.imwrite(str(crop_path), crop)

            decision = router.predict(crop_path if crop_path else crop)
            region_rows.append({
                **region.to_dict(),
                "path": str(crop_path) if crop_path else None,
                **decision.to_dict(),
            })
        region_total += len(region_rows)

        rollup_label, rollup_share = _rollup(
            [(r["label"], r["area_fraction"]) for r in region_rows]
        )
        routes.append({
            "index": board["index"],
            "timestamp": board["timestamp"],
            "path": board["path"],
            **frame_decision.to_dict(),
            "regions": region_rows,
            "rollup_label": rollup_label or frame_decision.label,
            "rollup_share": rollup_share,
        })

    frame_counts: dict[str, int] = {}
    region_counts: dict[str, int] = {}
    for route in routes:
        frame_counts[route["label"]] = frame_counts.get(route["label"], 0) + 1
        for region in route["regions"]:
            region_counts[region["label"]] = region_counts.get(region["label"], 0) + 1

    ambiguous = sum(
        1 for route in routes for region in route["regions"] if region["ambiguous"]
    )
    confidences = [r["confidence"] for route in routes for r in route["regions"]]

    stats = {
        "boards": len(routes),
        "regions": region_total,
        "router": router.name,
        "frame_label_counts": frame_counts,
        "region_label_counts": region_counts,
        "ambiguous_regions": ambiguous,
        "mean_region_confidence": (
            round(sum(confidences) / len(confidences), 4) if confidences else 0.0
        ),
        "agreement_frame_vs_rollup": round(
            sum(1 for r in routes if r["label"] == r["rollup_label"]) / len(routes), 4
        ) if routes else 0.0,
    }
    log.info(
        "board_route: %d board(s) -> %d region(s); regions %s, frames %s (%d ambiguous)",
        stats["boards"], region_total, region_counts, frame_counts, ambiguous,
    )
    result = {"routes": routes, "stats": stats}
    ctx.cache.save("board_route", result)
    return result


def _experts(ctx) -> dict:
    """One expert per label, constructed lazily on first use."""
    config, device = ctx.config, ctx.device

    def where(name: str) -> str:
        """The device this expert can actually run on, asked at load time.

        Per expert rather than once for the stage: by the time the third
        model loads, the card looks nothing like it did at the first, and a
        model that will not fit belongs on the CPU rather than waiting for
        memory that is not coming.
        """
        return gpu.device_for(name, device)

    return {
        "printed": lambda: PrintedTextExpert(
            lang=config.get("ocr.printed.lang", "en"),
            use_angle_cls=config.get("ocr.printed.use_angle_cls", True),
            min_confidence=config.get("ocr.printed.min_confidence", 0.5),
            device=where("printed"),
            enable_mkldnn=config.get("ocr.printed.enable_mkldnn", False),
            also_try=tuple(config.get("ocr.printed.also_try", ()) or ()),
        ),
        "handwriting": lambda: HandwritingExpert.from_config(
            config, device=where("handwriting")),
        "equation": lambda: EquationExpert(
            device=where("equation"),
            min_confidence=config.get("ocr.equation.min_confidence", 0.4),
        ),
        "diagram": lambda: DiagramExpert(
            caption=config.get("ocr.diagram.caption", True),
            device=where("diagram"),
        ),
    }


def _has_content(outputs) -> bool:
    """True if any attempt actually returned something to read."""
    for _, output in outputs:
        content = output.content
        if isinstance(content, str):
            if content.strip():
                return True
        elif content:
            return True
    return False


def _needs_retry(outputs, floor: float) -> bool:
    """True if nothing read yet is worth keeping.

    Either no attempt returned content, or the best of them is below the
    confidence floor - which for an equation reading means pix2tex produced
    something structurally implausible, and for a text reading means the engine
    was unsure of its own characters.
    """
    if not _has_content(outputs):
        return True
    best = max((o.confidence for _, o in outputs), default=0.0)
    return best < floor


def _quality(pair):
    """Rank two readings of the same crop: content first, then confidence.

    An empty high-confidence result is worse than useless - it looks like a
    blank board rather than a failed read.
    """
    _, output = pair
    content = output.content
    length = len(content if isinstance(content, str) else str(content))
    return (length > 0, output.confidence)


def stage_ocr(ctx) -> dict:
    """Run the routed expert on each region, then roll the regions up per board.

    When the router was not confident about a region, the runner-up expert is
    run too and the more confident reading wins. That costs time only on the
    crops the router itself flagged, and stops one bad routing decision from
    losing a block entirely.
    """
    if ctx.cache.has("ocr"):
        log.info("ocr: using cached result")
        return ctx.cache.load("ocr")

    routes = (ctx.results.get("board_route") or stage_board_route(ctx))["routes"]
    if not routes:
        return {"readings": [], "stats": {"boards": 0}}

    factories = _experts(ctx)
    built: dict[str, object] = {}
    recent: list[str] = []          # least recently used first

    def expert(label: str):
        """The expert for a label, keeping only what the card can hold.

        Every expert used to be built once and kept for the whole stage. On a
        4 GB card that is three resident OCR models at roughly 2.8 GB, on top
        of whatever the speech stage left behind - and when pix2tex went to
        load there was nothing left. It did not raise: it waited sixteen
        minutes for memory that was never coming, while the card sat at 0% and
        the log said nothing. A slide lecture survived only by needing fewer
        experts.

        So check a model fits before building it, and evict the one used
        longest ago if it does not. Loading costs seconds and a board usually
        needs one or two experts, so eviction is occasional rather than
        constant - and an occasional reload is worth paying to never stall.
        """
        if label in built:
            recent.remove(label)
            recent.append(label)
            return built[label]

        cost = gpu.EXPERT_COST_MB.get(label, 800)
        while recent and not gpu.fits(cost):
            evicted = recent.pop(0)
            log.info("ocr: releasing the %s expert to make room for %s",
                     evicted, label)
            gpu.release(built.pop(evicted, None))

        gpu.log_memory(f"before the {label} expert")
        built[label] = factories[label]()
        recent.append(label)
        gpu.log_memory(f"after the {label} expert")
        return built[label]

    hedge = ctx.config.get("ocr.hedge_when_ambiguous", True)
    retry_empty = ctx.config.get("ocr.retry_empty_readings", True)
    retry_floor = ctx.config.get("ocr.retry_confidence_floor", 0.6)
    equation_max_area = ctx.config.get("ocr.equation.max_area_fraction", 0.25)
    oversize_expert = ctx.config.get("ocr.equation.oversize_expert", "printed")
    retry_experts = tuple(ctx.config.get("ocr.retry_experts", ("printed",)))
    checkpoint_every = int(ctx.config.get("ocr.checkpoint_every_boards", 10))
    readings: list[dict] = []
    region_count = hedged = overridden = empty = 0
    total_regions = sum(len(r.get("regions") or [1]) for r in routes)
    started = time.monotonic()

    for board_number, route in enumerate(routes, start=1):
        items = route.get("regions") or []
        if not items:
            # No regions found (an empty board, or regions disabled): fall back
            # to the whole frame so a board is never silently skipped.
            items = [{
                "path": route["path"],
                "order": 0,
                "box": None,
                "area_fraction": 1.0,
                "label": route["label"],
                "confidence": route["confidence"],
                "scores": route["scores"],
                "router": route["router"],
                "ambiguous": route["ambiguous"],
            }]

        region_readings: list[dict] = []
        for item in items:
            decision = RoutingDecision.from_dict({
                k: item[k]
                for k in ("label", "confidence", "scores", "router", "ambiguous")
            })

            # A region covering much of the board is not a single equation, and
            # pix2tex only reads single equations - it has no detector. Handing
            # it a 1600x900 block costs minutes and returns the collapsed
            # output we already penalise: measured on the handwriting lecture,
            # one board of seven such regions ran for 26 minutes against 77
            # seconds for a normal one.
            #
            # So oversized equation regions go to an expert that segments
            # internally instead. This is a routing correction, not a
            # preference: the router answered "what kind of content is this",
            # which was reasonable, but the question for a block that large is
            # "which reader can take it at all".
            oversized = float(item.get("area_fraction", 0.0)) > equation_max_area
            if decision.label == "equation" and oversized:
                log.debug(
                    "board %s region %s covers %.0f%% of the board; too large "
                    "for pix2tex, reading it as %s instead",
                    route["index"], item["order"],
                    100 * float(item.get("area_fraction", 0.0)), oversize_expert,
                )
                decision = RoutingDecision(
                    label=oversize_expert,
                    confidence=decision.confidence,
                    scores=decision.scores,
                    router=f"{decision.router}+oversize",
                    ambiguous=decision.ambiguous,
                )
            payload = {
                "path": item["path"] or route["path"],
                "timestamp": route["timestamp"],
                "index": route["index"],
            }

            attempts = [decision.label]
            if hedge and decision.ambiguous and decision.runners_up:
                attempts.append(decision.runners_up[0])

            outputs = []
            for label in attempts:
                try:
                    outputs.append((label, expert(label).process(payload)))
                except Exception as exc:
                    log.warning(
                        "%s expert failed on board %s region %s: %s",
                        label, route["index"], item["order"], exc,
                    )

            # Verify the *output*, not the routing. Two failures look fine to
            # the router and are indistinguishable downstream:
            #
            #   empty   - a failed read is not a blank board
            #   garbage - a mis-routed text block comes back as fluent LaTeX
            #
            # The second is the costlier one. A 21%-of-board text block on the
            # reference lecture was routed to the equation expert, returned
            # \begin{array}{l}{{\left|\left.\cos\vartheta... at confidence 0.48
            # and was dropped from the text projection, taking that board from
            # 2.6% CER to 39.2%. The same crop read by the text expert scores
            # 0.99. Genuine equations score ~0.95, so the floor separates them
            # cleanly, and the retry costs a pass only where it is earned.
            # The retry uses the *fast* text engine only. Retrying with TrOCR
            # as well tripled the cost of the handwriting lecture for no
            # measured gain: its readings average 0.307 confidence, because
            # handwritten maths is genuinely hard to score, so the floor fires
            # on nearly every region and each TrOCR pass costs ~30s against
            # PaddleOCR's ~4.5s. PaddleOCR is what recovered the mis-routed
            # text block that motivated this, and a region that is really
            # handwriting was already routed there in the first place.
            if retry_empty and _needs_retry(outputs, retry_floor):
                for label in retry_experts:
                    if label in attempts:
                        continue
                    try:
                        outputs.append((label, expert(label).process(payload)))
                    except Exception as exc:
                        log.warning("retry %s failed on board %s region %s: %s",
                                    label, route["index"], item["order"], exc)
                    if not _needs_retry(outputs, retry_floor):
                        break
            if not outputs:
                continue

            chosen_label, chosen = max(outputs, key=_quality)
            region_count += 1
            if len(outputs) > 1:
                hedged += 1
            if chosen_label != decision.label:
                overridden += 1
            if not chosen.content:
                empty += 1

            region_readings.append({
                "order": item["order"],
                "box": item["box"],
                "path": item["path"],
                "area_fraction": item["area_fraction"],
                "routed_label": decision.label,
                "used_label": chosen_label,
                "hedged": len(outputs) > 1,
                **chosen.to_dict(),
            })

        # Progress, every board. Without it this stage is a black box for as
        # long as an hour: it caches only on completion, so "still working" and
        # "hung" look identical from outside.
        elapsed = time.monotonic() - started
        rate = elapsed / max(1, region_count)
        log.info(
            "ocr: board %d/%d done (%d/%d regions, %.1fs/region, ~%.0fs left)",
            board_number, len(routes), region_count, total_regions, rate,
            max(0.0, rate * (total_regions - region_count)),
        )

        readings.append({
            "index": route["index"],
            "timestamp": route["timestamp"],
            "path": route["path"],
            "regions": region_readings,
            **_frame_reading(region_readings, route),
        })

        # Save what has been read so far. This stage used to cache only on
        # completion, so a failure at board 13 of 98 threw away twenty
        # minutes of GPU work - which is exactly what the memory stall cost.
        # A partial file also lets a rerun resume instead of starting over.
        if board_number % checkpoint_every == 0:
            ctx.cache.save("ocr_partial", {
                "readings": readings,
                "stats": {"boards": len(readings), "regions": region_count,
                          "complete": False},
            })

    gpu.release(*built.values())
    built.clear()
    recent.clear()
    gpu.log_memory("after ocr")
    ctx.cache.clear("ocr_partial")

    stats = {
        "boards": len(readings),
        "regions": region_count,
        "hedged": hedged,
        "overridden": overridden,
        "empty": empty,
        "mean_confidence": round(
            sum(r["confidence"] for r in readings) / len(readings), 4
        ) if readings else 0.0,
    }
    log.info(
        "ocr: %d region(s) across %d board(s) read (%d hedged, %d re-routed, %d empty)",
        region_count, stats["boards"], hedged, overridden, empty,
    )
    result = {"readings": readings, "stats": stats}
    ctx.cache.save("ocr", result)
    return result


def _frame_reading(region_readings: list[dict], route: dict) -> dict:
    """Collapse a board's regions into one frame-level reading.

    Regions are concatenated in reading order, which is how a person would read
    the board, and the frame confidence is the area-weighted mean of the region
    confidences - a confident reading of a caption should not outweigh a shaky
    reading of the main derivation.
    """
    ordered = sorted(region_readings, key=lambda r: r["order"])
    parts = [
        str(r["content"]).strip() for r in ordered
        if isinstance(r["content"], str) and str(r["content"]).strip()
    ]
    weights = sum(r["area_fraction"] for r in ordered) or 1.0
    confidence = sum(
        r["confidence"] * r["area_fraction"] for r in ordered
    ) / weights if ordered else 0.0

    # Text-only projection, kept beside the full roll-up so the two questions
    # can be scored apart. "How well is the board's text read?" and "does the
    # router send each region to the right expert?" are different failures with
    # different fixes, and mixing them makes both unreadable: a caption the
    # router mislabels as an equation comes back as LaTeX, which against prose
    # ground truth is pure insertion and pushed frame CER over 100%.
    text_parts: list[str] = []
    for r in ordered:
        if r["used_label"] in ("printed", "handwriting"):
            if isinstance(r["content"], str) and r["content"].strip():
                text_parts.append(r["content"].strip())
        elif r["used_label"] == "diagram":
            # A diagram's labels are board text too - axis names, "Object",
            # "Mirror 1", "Candle" - and the diagram expert already reads them
            # with the printed-text engine. Excluding them lost real text:
            # measured on the reference deck, nine of thirteen boards returned
            # under 80% of their transcribed length, and board 11 returned
            # nothing at all because its entire text slide was routed to the
            # diagram expert as one region.
            labels = (r.get("meta") or {}).get("label_text", "")
            if labels.strip():
                text_parts.append(labels.strip())

    label, _ = _rollup([(r["used_label"], r["area_fraction"]) for r in ordered])
    return {
        "content": "\n".join(parts),
        "text_content": "\n".join(text_parts),
        "confidence": round(min(1.0, max(0.0, confidence)), 4),
        "modality": label or route["label"],
        "routed_label": route["label"],
        "used_label": label or route["label"],
        "start": route["timestamp"],
        "end": route["timestamp"],
        "meta": {"regions": len(ordered)},
    }


def stage_ocr_correct(ctx) -> dict:
    """Repair OCR using the words the lecturer spoke near each frame.

    Correction runs per region, because the fuzzy match works on a vocabulary
    built from the transcript around that timestamp and a region is what carries
    a timestamp's worth of content. The frame-level text is then rebuilt from
    the corrected regions rather than corrected twice.
    """
    if ctx.cache.has("ocr_correct"):
        log.info("ocr_correct: using cached result")
        return ctx.cache.load("ocr_correct")

    readings = (ctx.results.get("ocr") or stage_ocr(ctx))["readings"]
    if not readings:
        return {"readings": [], "stats": {"boards": 0}}

    if not ctx.config.get("ocr_correction.enabled", True):
        log.info("ocr_correct: disabled in config")
        return {"readings": readings,
                "stats": {"boards": len(readings), "enabled": False}}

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
    regions_changed = 0

    for reading in readings:
        new_regions: list[dict] = []
        for region in reading.get("regions", []):
            content = region["content"]
            if not isinstance(content, str) or not content.strip():
                new_regions.append({**region, "correction": None})
                continue

            result = correct_board_text(
                content, sentences, reading["timestamp"], ctx.config,
                keywords=keywords,
            )
            total_changes += result.changed
            if result.changed:
                regions_changed += 1
            new_regions.append({
                **region,
                "content_raw": content,
                "content": result.text,
                "correction": result.to_dict(),
            })

        frame = _frame_reading(new_regions, {
            "label": reading.get("routed_label", ""),
            "timestamp": reading["timestamp"],
        }) if new_regions else {}
        merged = {**reading, "regions": new_regions}
        if frame:
            # Keep the pre-correction frame text so the evaluation can score the
            # same frames twice and attribute the difference to the correction.
            merged["content_raw"] = reading["content"]
            merged["text_content_raw"] = reading.get("text_content", "")
            merged.update(frame)
        corrected.append(merged)

    stats = {
        "boards": len(corrected),
        "regions": sum(len(r.get("regions", [])) for r in corrected),
        "tokens_corrected": total_changes,
        "regions_changed": regions_changed,
        "boards_changed": sum(
            1 for r in corrected
            if any((g.get("correction") or {}).get("changed") for g in r.get("regions", []))
        ),
        "keywords": len(keywords),
    }
    log.info(
        "ocr_correct: %d token(s) fixed across %d region(s) on %d board(s)",
        total_changes, regions_changed, stats["boards_changed"],
    )
    result = {"readings": corrected, "stats": stats, "keywords": keywords}
    ctx.cache.save("ocr_correct", result)
    return result
