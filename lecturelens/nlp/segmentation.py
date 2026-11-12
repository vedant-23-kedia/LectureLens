"""Topic segmentation: cleaned sentences -> timed sections.

A TextTiling-style method (Hearst, 1997) with sentence embeddings standing in
for the original's word overlap:

    1. embed every sentence with all-MiniLM-L6-v2
    2. at each gap between sentence i-1 and i, take the mean embedding of the
       `window` sentences on each side and measure their cosine similarity
       -> a coherence curve over the lecture
    3. smooth the curve with a moving average, because single off-topic asides
       produce one-gap dips that are not topic changes
    4. score each local minimum by *depth*: how far the curve climbs again on
       both sides. A shallow dip inside one topic scores low; a real topic
       change scores high
    5. cut where depth exceeds the threshold, then enforce min/max section
       length so a section is a usable study unit

Depth, rather than raw similarity, is what makes this robust: lecturers vary in
how tightly they stay on topic, so the absolute similarity level differs per
lecture while the *shape* of a topic boundary does not.
"""

from __future__ import annotations

import logging

import numpy as np

from lecturelens.schema import Section, Sentence

log = logging.getLogger(__name__)

_MODEL_CACHE: dict[str, object] = {}


def load_embedder(model_name: str, device: str = "cpu"):
    """Load and cache a sentence-transformers model."""
    key = f"{model_name}:{device}"
    if key not in _MODEL_CACHE:
        from sentence_transformers import SentenceTransformer

        log.info("loading embedder %s on %s", model_name, device)
        _MODEL_CACHE[key] = SentenceTransformer(model_name, device=device)
    return _MODEL_CACHE[key]


def embed_sentences(
    sentences: list[Sentence], model_name: str, device: str = "cpu"
) -> np.ndarray:
    """-> (n, dim) L2-normalised embeddings, so a dot product is cosine similarity."""
    embedder = load_embedder(model_name, device)
    vectors = embedder.encode(
        [s.text for s in sentences],
        batch_size=32,
        show_progress_bar=False,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    return np.asarray(vectors, dtype=np.float32)


def coherence_curve(embeddings: np.ndarray, window: int = 3) -> np.ndarray:
    """Cosine similarity across each sentence gap.

    Returns an array of length n-1, where index i scores the gap between
    sentence i and sentence i+1. Windows shrink at the edges rather than being
    padded, so the first and last gaps are still scored on real sentences.
    """
    n = len(embeddings)
    if n < 2:
        return np.array([], dtype=np.float32)

    scores = np.empty(n - 1, dtype=np.float32)
    for i in range(n - 1):
        left = embeddings[max(0, i - window + 1) : i + 1].mean(axis=0)
        right = embeddings[i + 1 : min(n, i + 1 + window)].mean(axis=0)
        # Re-normalise: the mean of unit vectors is not a unit vector.
        left /= np.linalg.norm(left) + 1e-9
        right /= np.linalg.norm(right) + 1e-9
        scores[i] = float(np.dot(left, right))
    return scores


def smooth(curve: np.ndarray, width: int = 2) -> np.ndarray:
    """Moving average, so a single-sentence aside does not read as a boundary."""
    if width <= 1 or len(curve) < 3:
        return curve
    kernel_size = min(2 * width + 1, len(curve))
    kernel = np.ones(kernel_size, dtype=np.float32) / kernel_size
    # 'same' with edge padding keeps the curve the same length and stops the
    # ends drooping towards zero, which would fake a boundary at each end.
    padded = np.pad(curve, (kernel_size // 2, kernel_size // 2), mode="edge")
    return np.convolve(padded, kernel, mode="valid")[: len(curve)]


def depth_scores(curve: np.ndarray) -> np.ndarray:
    """Depth of the valley at each gap.

    For every local minimum, climb left and right to the nearest peak and sum
    the two rises. Non-minima score 0. This is Hearst's depth score.
    """
    n = len(curve)
    depths = np.zeros(n, dtype=np.float32)
    for i in range(n):
        if (i > 0 and curve[i] > curve[i - 1]) or (
            i < n - 1 and curve[i] > curve[i + 1]
        ):
            continue   # not a local minimum

        left_peak = curve[i]
        j = i
        while j > 0 and curve[j - 1] >= curve[j]:
            j -= 1
            left_peak = max(left_peak, curve[j])

        right_peak = curve[i]
        j = i
        while j < n - 1 and curve[j + 1] >= curve[j]:
            j += 1
            right_peak = max(right_peak, curve[j])

        depths[i] = (left_peak - curve[i]) + (right_peak - curve[i])
    return depths


def choose_boundaries(
    sentences: list[Sentence],
    depths: np.ndarray,
    depth_threshold: float,
    min_section_seconds: float,
    max_section_seconds: float,
) -> list[int]:
    """Pick cut points: sentence indices that start a new section.

    Candidates are taken strongest-first so that when two boundaries are too
    close together the better one survives. Afterwards any section still longer
    than `max_section_seconds` is split at its deepest internal valley, because
    an eight-minute section is not a usable study unit even if the lecturer
    never changed topic.
    """
    if not len(depths):
        return []

    candidates = sorted(
        (i for i in range(len(depths)) if depths[i] >= depth_threshold),
        key=lambda i: -depths[i],
    )

    accepted: list[int] = []
    for gap in candidates:
        boundary = gap + 1   # the gap after sentence `gap` starts a section here
        if _respects_min_length(boundary, accepted, sentences, min_section_seconds):
            accepted.append(boundary)

    accepted = sorted(accepted)
    accepted = _split_overlong(
        accepted, sentences, depths, max_section_seconds, min_section_seconds
    )
    log.info(
        "%d boundaries from %d candidates (threshold %.2f)",
        len(accepted), len(candidates), depth_threshold,
    )
    return accepted


def _respects_min_length(
    boundary: int,
    accepted: list[int],
    sentences: list[Sentence],
    min_seconds: float,
) -> bool:
    """True if cutting here leaves both neighbours at least `min_seconds` long."""
    edges = sorted({0, len(sentences)} | set(accepted))
    previous = max(e for e in edges if e <= boundary)
    following = min(e for e in edges if e > boundary)
    before = sentences[boundary - 1].end - sentences[previous].start
    after = sentences[following - 1].end - sentences[boundary].start
    return before >= min_seconds and after >= min_seconds


def _split_overlong(
    accepted: list[int],
    sentences: list[Sentence],
    depths: np.ndarray,
    max_seconds: float,
    min_seconds: float,
) -> list[int]:
    """Recursively cut sections longer than `max_seconds` at their best valley."""
    edges = sorted({0, *accepted, len(sentences)})
    extra: list[int] = []
    for start, end in zip(edges, edges[1:]):
        duration = sentences[end - 1].end - sentences[start].start
        if duration <= max_seconds or end - start < 4:
            continue
        inner = [
            i for i in range(start, end - 1)
            if sentences[i].end - sentences[start].start >= min_seconds
            and sentences[end - 1].end - sentences[i + 1].start >= min_seconds
        ]
        if not inner:
            continue
        best = max(inner, key=lambda i: depths[i] if i < len(depths) else 0.0)
        extra.append(best + 1)

    if not extra:
        return accepted
    return _split_overlong(
        sorted(set(accepted) | set(extra)), sentences, depths, max_seconds, min_seconds
    )


def build_sections(sentences: list[Sentence], boundaries: list[int]) -> list[Section]:
    """Group sentences into Sections between the boundaries."""
    edges = sorted({0, *boundaries, len(sentences)})
    sections: list[Section] = []
    for index, (start, end) in enumerate(zip(edges, edges[1:])):
        group = sentences[start:end]
        if not group:
            continue
        sections.append(
            Section(
                index=len(sections),
                start=group[0].start,
                end=group[-1].end,
                sentences=group,
                meta={"sentence_range": [start, end]},
            )
        )
    return sections


def segment(
    sentences: list[Sentence], config, device: str = "cpu"
) -> tuple[list[Section], dict]:
    """Run the segmentation stage. Returns sections plus a stats dict."""
    if not sentences:
        return [], {"sentences": 0, "sections": 0}

    if len(sentences) < 4:
        log.warning("only %d sentences; keeping one section", len(sentences))
        return build_sections(sentences, []), {
            "sentences": len(sentences),
            "sections": 1,
            "note": "too few sentences to segment",
        }

    embeddings = embed_sentences(
        sentences, config.get("segmentation.embedding_model"), device
    )
    raw = coherence_curve(embeddings, window=config.get("segmentation.window", 3))
    curve = smooth(raw, width=config.get("segmentation.smoothing", 2))
    depths = depth_scores(curve)

    boundaries = choose_boundaries(
        sentences,
        depths,
        depth_threshold=config.get("segmentation.depth_threshold", 0.25),
        min_section_seconds=config.get("segmentation.min_section_seconds", 45),
        max_section_seconds=config.get("segmentation.max_section_seconds", 600),
    )
    sections = build_sections(sentences, boundaries)

    stats = {
        "sentences": len(sentences),
        "sections": len(sections),
        "mean_coherence": round(float(curve.mean()), 3) if len(curve) else 0.0,
        "max_depth": round(float(depths.max()), 3) if len(depths) else 0.0,
        "boundaries": boundaries,
        "section_seconds": [round(s.duration, 1) for s in sections],
    }
    log.info(
        "%d sections, mean coherence %.3f, durations %s",
        len(sections), stats["mean_coherence"],
        [f"{d:.0f}s" for d in stats["section_seconds"]],
    )
    return sections, stats
