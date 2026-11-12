"""Scoring topic segmentation against reference boundaries.

Creator-authored YouTube chapters give us human-labelled topic boundaries for
free, so the segmentation stage can be measured instead of eyeballed. Two
families of metric, because they answer different questions:

- **boundary precision / recall / F1 at a tolerance.** A predicted boundary
  counts as correct if a reference boundary lies within `tolerance` seconds.
  Precision asks "are the cuts I made real?", recall asks "did I find all the
  real ones?". A tolerance is essential: a human writing chapter marks rounds
  to the nearest sensible moment, and a cut 8 seconds early is not an error in
  any way that matters to a reader.

- **WindowDiff** (Pevzner & Hearst, 2002). F1 is unforgiving about near misses
  and blind to how badly a miss misses. WindowDiff slides a window across the
  lecture and counts positions where the number of boundaries inside it differs
  between hypothesis and reference, so being a little wrong scores better than
  being very wrong. Lower is better; 0 is perfect.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict


@dataclass
class SegmentationScore:
    precision: float
    recall: float
    f1: float
    window_diff: float
    hypothesis_count: int
    reference_count: int
    tolerance: float
    mean_offset: float          # mean seconds between a matched pair
    matched_offsets: list[float]

    def to_dict(self) -> dict:
        return asdict(self)

    def summary(self) -> str:
        return (
            f"P={self.precision:.0%} R={self.recall:.0%} F1={self.f1:.0%} "
            f"WD={self.window_diff:.3f} "
            f"({self.hypothesis_count} predicted vs {self.reference_count} "
            f"reference, +/-{self.tolerance:.0f}s)"
        )


def _interior(boundaries: list[float], total: float, epsilon: float = 1.0) -> list[float]:
    """Drop boundaries at the very start and end.

    Every segmentation trivially "agrees" that the lecture begins at 0 and ends
    at the end, so counting those inflates every score.
    """
    return sorted(
        b for b in boundaries if epsilon < b < total - epsilon
    )


def boundary_prf(
    hypothesis: list[float], reference: list[float], tolerance: float = 20.0
) -> tuple[float, float, float, list[float]]:
    """Precision, recall, F1 and the offsets of matched pairs.

    Matching is one-to-one and greedy by closeness, so two predicted boundaries
    cannot both claim credit for the same reference boundary.
    """
    if not hypothesis and not reference:
        return 1.0, 1.0, 1.0, []
    if not hypothesis or not reference:
        return 0.0, 0.0, 0.0, []

    pairs = sorted(
        (
            (abs(h - r), h, r)
            for h in hypothesis
            for r in reference
            if abs(h - r) <= tolerance
        )
    )
    used_hypothesis: set[float] = set()
    used_reference: set[float] = set()
    offsets: list[float] = []
    for distance, h, r in pairs:
        if h in used_hypothesis or r in used_reference:
            continue
        used_hypothesis.add(h)
        used_reference.add(r)
        offsets.append(distance)

    matched = len(offsets)
    precision = matched / len(hypothesis)
    recall = matched / len(reference)
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return precision, recall, f1, offsets


def window_diff(
    hypothesis: list[float],
    reference: list[float],
    total: float,
    bin_seconds: float = 5.0,
    window: int | None = None,
) -> float:
    """WindowDiff over fixed time bins. Lower is better.

    Time bins rather than sentences, because the reference comes from chapter
    timestamps and has no sentence structure to share with the hypothesis.
    """
    if total <= 0:
        return 0.0
    bins = max(2, int(total / bin_seconds))

    def to_vector(boundaries: list[float]) -> list[int]:
        vector = [0] * bins
        for boundary in boundaries:
            index = min(bins - 1, max(0, int(boundary / total * bins)))
            vector[index] = 1
        return vector

    hypothesis_vector = to_vector(hypothesis)
    reference_vector = to_vector(reference)

    if window is None:
        # The conventional choice: half the mean reference segment length.
        segments = len(reference) + 1
        window = max(2, int(bins / (2 * segments)))

    positions = bins - window
    if positions <= 0:
        return 0.0

    disagreements = sum(
        1
        for i in range(positions)
        if sum(reference_vector[i : i + window]) != sum(hypothesis_vector[i : i + window])
    )
    return disagreements / positions


def score_segmentation(
    predicted_boundaries: list[float],
    reference_boundaries: list[float],
    total_duration: float,
    tolerance: float = 20.0,
    bin_seconds: float = 5.0,
) -> SegmentationScore:
    """Score one lecture's segmentation against its reference boundaries."""
    hypothesis = _interior(predicted_boundaries, total_duration)
    reference = _interior(reference_boundaries, total_duration)

    precision, recall, f1, offsets = boundary_prf(hypothesis, reference, tolerance)
    return SegmentationScore(
        precision=precision,
        recall=recall,
        f1=f1,
        window_diff=window_diff(hypothesis, reference, total_duration, bin_seconds),
        hypothesis_count=len(hypothesis),
        reference_count=len(reference),
        tolerance=tolerance,
        mean_offset=sum(offsets) / len(offsets) if offsets else 0.0,
        matched_offsets=[round(o, 1) for o in offsets],
    )


def score_sections(sections, reference_chapters: list[dict], tolerance: float = 20.0):
    """Convenience wrapper taking Section objects and cached chapter dicts."""
    if not sections:
        raise ValueError("no sections to score")
    predicted = [s.start for s in sections]
    reference = [c["start"] for c in reference_chapters]
    total = sections[-1].end
    return score_segmentation(predicted, reference, total, tolerance=tolerance)
