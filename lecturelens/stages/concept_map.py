"""Phase 6 stage: build the concept map and render it.

networkx holds the graph and pyvis renders it, with a plain-HTML fallback so a
missing optional dependency costs a nicer view rather than the artefact.
"""

from __future__ import annotations

import html
import json
import logging
from pathlib import Path

log = logging.getLogger(__name__)


def _fused(ctx) -> list[dict]:
    from lecturelens.stages.fusion import stage_fuse

    data = ctx.results.get("fuse") or stage_fuse(ctx)
    return data.get("sections", [])


def _key_terms(ctx) -> list[str]:
    from lecturelens.stages.notes import stage_notes

    data = ctx.results.get("notes") or stage_notes(ctx)
    terms: list[str] = []
    for note in data.get("sections", []):
        for term in note.get("key_terms") or []:
            if term not in terms:
                terms.append(term)
    return terms


def render_html(concept_map, title: str) -> str:
    """Interactive graph, via pyvis when available."""
    try:
        from pyvis.network import Network
    except ImportError:
        log.warning("pyvis not installed; writing a plain listing instead")
        return _plain_html(concept_map, title)

    try:
        net = Network(height="760px", width="100%", directed=True,
                      bgcolor="#ffffff", font_color="#1a1a1a",
                      cdn_resources="in_line")
        net.barnes_hut(spring_length=180)
        for node in concept_map.nodes:
            net.add_node(
                node["id"], label=node["label"],
                value=max(1, node["degree"]),
                color="#2d6cdf" if node["is_key_term"] else "#9bb4dd",
                title=f"{node['label']} - {node['degree']} connection(s)",
            )
        for edge in concept_map.edges:
            net.add_edge(edge["source"], edge["target"], label=edge["label"],
                         title=edge["sentence"])
        return net.generate_html(notebook=False)
    except Exception as exc:
        log.warning("pyvis rendering failed (%s); writing a plain listing", exc)
        return _plain_html(concept_map, title)


def _plain_html(concept_map, title: str) -> str:
    """Readable without JavaScript, so the artefact always exists."""
    rows = "\n".join(
        f"<tr><td>{html.escape(e['source'])}</td>"
        f"<td><em>{html.escape(e['label'])}</em></td>"
        f"<td>{html.escape(e['target'])}</td></tr>"
        for e in concept_map.edges
    )
    return f"""<!doctype html>
<html><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>
 body {{ font-family: system-ui, sans-serif; max-width: 48em; margin: 2em auto; }}
 table {{ border-collapse: collapse; width: 100%; }}
 td {{ border-bottom: 1px solid #e2e8f0; padding: .45em .6em; }}
 em {{ color: #2d6cdf; }}
</style></head>
<body><h1>{html.escape(title)}</h1>
<p>{len(concept_map.nodes)} concepts, {len(concept_map.edges)} relations.</p>
<table>{rows}</table></body></html>
"""


def stage_concept_map(ctx) -> dict:
    """Extract concepts and relations, and write concept_map.html.

    The graph is cached; the HTML is written every run. Caching the output
    *path* instead meant a second run with a different --output reported a
    file sitting in the previous run's directory, and the artefact the brief
    asks for was simply absent from the one the user named.
    """
    from lecturelens.experts.concept_map import ConceptMap, build_map

    cached = ctx.cache.load("concept_map") if ctx.cache.has("concept_map") else None
    if cached:
        log.info("concept_map: using cached graph")
        concept_map = ConceptMap(
            nodes=cached.get("nodes", []), edges=cached.get("edges", []),
            stats={k: v for k, v in cached.get("stats", {}).items() if k != "path"},
        )
        return _write(ctx, concept_map)

    sections = _fused(ctx)
    if not sections:
        return {"nodes": [], "edges": [], "stats": {"nodes": 0}}

    mode = ctx.config.get("concept_map.relation_extraction", "spacy")
    if mode == "llm":
        log.info("concept_map.relation_extraction=llm but no provider is "
                 "available; using the spaCy dependency parse")

    concept_map = build_map(
        sections,
        key_terms=_key_terms(ctx),
        max_nodes=ctx.config.get("concept_map.max_nodes", 60),
        model=ctx.config.get("cleaning.spacy_model", "en_core_web_sm"),
    )

    log.info(
        "concept_map: %d concept(s), %d relation(s) kept of %d found",
        concept_map.stats["nodes"], concept_map.stats["relations_kept"],
        concept_map.stats["relations_found"],
    )
    return _write(ctx, concept_map)


def _write(ctx, concept_map) -> dict:
    """Render the graph into whichever directory this run is writing to."""
    out_dir = Path(ctx.output_dir) if getattr(ctx, "output_dir", None) \
        else Path(ctx.cache.dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    metadata_path = Path(ctx.cache.dir) / "metadata.json"
    title = f"Concept map - {ctx.cache.video_id}"
    if metadata_path.exists():
        try:
            title = json.loads(metadata_path.read_text(encoding="utf-8")).get(
                "title", title)
        except (ValueError, OSError):
            pass

    path = out_dir / "concept_map.html"
    path.write_text(render_html(concept_map, title), encoding="utf-8")
    log.info("concept_map: wrote %s", path)

    result = {**concept_map.to_dict(),
              "stats": {**concept_map.stats, "path": str(path)}}
    ctx.cache.save("concept_map", result)
    return result
