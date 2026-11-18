"""What kind of lecture video is this, judged by how its picture changes.

A 35-minute animated explainer produced 98 board states and 174 regions - 26
minutes of OCR, and the memory stall that cost an afternoon - while an
18-minute slide deck produced 28. The first thought was that one set of
keyframe settings does not suit every lecture, and that naming the type would
let each one be read differently.

Half of that held up. The naming works, and the useful signal turned out not
to be the obvious one. Animation was expected to change constantly; measured,
it has the *lowest* mean change of any lecture here, because an animated
explainer holds a near-static frame with small moving parts and then cuts to
a new scene. Low mean, many sharp peaks. A whiteboard is different again: its
content only ever accumulates, so nothing it does is ever a big change.

    lecture                 mean   max    peaks/min
    slides (physics)        0.209  0.761  1.27
    slides (history)        0.128  0.930  1.57
    slides (economics)      0.213  0.750  1.60
    whiteboard              0.080  0.194  0.59
    animated                0.074  0.942  2.98

So the discriminators are **how often the picture changes sharply** and
**whether it ever changes sharply at all** - not how much it changes on
average. On that rule the classifier names all five lectures correctly.

The other half did not hold up: see `SETTINGS` for the measurement that
showed adapting the keyframe gap per type loses content rather than saving
work, and why nothing is adapted. What remains is a label, recorded with the
keyframes so results can be read per video type, computed from scores the
keyframe pass already has and therefore free.

It reports its own confidence. Five lectures is enough to see the pattern and
not enough to be certain of a boundary, so a video near one is labelled
`unknown`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

log = logging.getLogger(__name__)

#: A board whose picture never changes sharply is one nothing is ever wiped
#: from: writing accumulates. The whiteboard lecture peaks at 0.194 where
#: every slide deck here exceeds 0.74, so the gap is wide and the boundary
#: sits in the middle of it rather than against either edge.
BOARD_MAX_CHANGE = 0.45

#: Sharp changes per minute. Slides land at 1.3-1.6, the animated lecture at
#: 3.0. The boundary is set nearer the animated end: calling a slide deck
#: animated would thin out its boards, and a board missed is content lost,
#: while the reverse only costs time.
ANIMATED_PEAKS_PER_MIN = 2.3
SLIDES_PEAKS_PER_MIN = 2.0

#: Per-type overrides - and after measurement, deliberately empty.
#:
#: The plan was to widen the keyframe gap for animation, on the reasoning that
#: consecutive scenes of an explainer are the same diagram mid-build, so the
#: later capture subsumes the earlier. That was measured against the OCR this
#: project already had on disk, by asking what words a wider gap would lose
#: that are not also spoken in the transcript - and the reasoning was wrong:
#:
#:     lecture              min_gap  boards   words lost
#:     animated                  10      98      0   (baseline)
#:     animated                  15      81     21
#:     animated                  20      63     29
#:     animated                  25      47     47   <- proposed here
#:     slides (economics)        15      13     36
#:     slides (physics)          15      21     10
#:     whiteboard                20      15      0   (changes already far apart)
#:
#: "Words lost" counts only words that no surviving board contains *and* the
#: narrator never speaks, with OCR noise filtered out, so it is content the
#: notes would no longer have from either channel.
#: `scripts/keyframe_gap_experiment.py` reproduces the table.
#:
#: The curve has no knee: every board dropped costs content. Of the 47 words
#: the 25s gap loses, about 19 are still OCR fragments that the noise filter
#: is too simple to catch ('ceco', 'mitarlor', 'ompetitive'), so the honest
#: figure is nearer 28 - but those 28 are the proper nouns a student cannot
#: revise without: GATT, Marshall, opium, Sub-Saharan, October, colonisers.
#: An animated explainer does not linger on one diagram; it cuts to genuinely
#: new content three times a minute, which is exactly what the peak rate said
#: and exactly what should have been believed.
#:
#: So nothing is overridden. The whiteboard entry is empty too: widening cost
#: it nothing, but only because its own changes are already further apart than
#: any gap tried, which makes the setting untested rather than validated.
#:
#: What the classifier is kept for is the part that did hold up: it names the
#: video type correctly on all five lectures, and the name is worth recording
#: alongside the keyframes so results can be read per type. The cost of the
#: animated lecture - 98 boards, 26 minutes of OCR - is real, and it is paid
#: by the memory management in `lecturelens.gpu`, not by discarding content.
SETTINGS: dict[str, dict] = {
    "animated": {},
    "board": {},
    "slides": {},
    "unknown": {},
}


@dataclass
class VideoType:
    """What the picture's behaviour says this lecture is."""

    name: str                  # slides | board | animated | unknown
    confidence: float          # 0..1, and deliberately modest
    reason: str
    peaks_per_minute: float
    max_change: float
    mean_change: float

    def to_dict(self) -> dict:
        return {
            "type": self.name,
            "confidence": round(self.confidence, 2),
            "reason": self.reason,
            "peaks_per_minute": round(self.peaks_per_minute, 2),
            "max_change": round(self.max_change, 3),
            "mean_change": round(self.mean_change, 3),
        }


def classify(scores, duration_seconds: float, threshold: float) -> VideoType:
    """Name the kind of video, from its own change scores.

    `threshold` is the adaptive cutoff the keyframe pass already chose, so a
    "peak" here means the same thing it means there.
    """
    import numpy as np

    values = [float(s) for s in scores if s is not None]
    minutes = max(duration_seconds / 60.0, 1e-6)
    if len(values) < 10:
        return VideoType("unknown", 0.0, "too few samples to judge",
                         0.0, 0.0, 0.0)

    array = np.asarray(values, dtype=float)
    mean_change = float(array.mean())
    max_change = float(array.max())
    peaks = int((array >= threshold).sum())
    per_minute = peaks / minutes

    if max_change < BOARD_MAX_CHANGE:
        # Nothing on this surface is ever replaced, only added to.
        margin = (BOARD_MAX_CHANGE - max_change) / BOARD_MAX_CHANGE
        return VideoType("board", min(0.9, 0.5 + margin),
                         f"nothing ever changes sharply (max {max_change:.2f})",
                         per_minute, max_change, mean_change)

    if per_minute >= ANIMATED_PEAKS_PER_MIN:
        margin = min(1.0, (per_minute - ANIMATED_PEAKS_PER_MIN) / 2.0)
        return VideoType("animated", min(0.9, 0.5 + margin),
                         f"{per_minute:.1f} sharp changes a minute",
                         per_minute, max_change, mean_change)

    if per_minute <= SLIDES_PEAKS_PER_MIN:
        return VideoType("slides", 0.7,
                         f"{per_minute:.1f} sharp changes a minute",
                         per_minute, max_change, mean_change)

    # Between the two. Five lectures place the boundary roughly and not
    # precisely, and guessing here would change how a lecture is read on the
    # strength of a number nobody has validated.
    return VideoType("unknown", 0.3,
                     f"{per_minute:.1f} sharp changes a minute is between "
                     f"slides and animation",
                     per_minute, max_change, mean_change)


def settings_for(video_type: VideoType, minimum_confidence: float = 0.5) -> dict:
    """Keyframe overrides for a type, or nothing if the call was a close one.

    `SETTINGS` is empty, so today this returns nothing for every type. The
    guard stays because it is the reason it is empty: a confident wrong answer
    here costs content, and thinning a lecture's boards loses material no
    later stage can recover. Anything added to `SETTINGS` later passes this
    check before it reaches the keyframe pass.
    """
    if video_type.confidence < minimum_confidence:
        log.info("video type %s at %.0f%% confidence; keeping the defaults",
                 video_type.name, 100 * video_type.confidence)
        return {}
    overrides = SETTINGS.get(video_type.name, {})
    if overrides:
        log.info("video looks like %s (%s); %s", video_type.name,
                 video_type.reason,
                 ", ".join(f"{k}={v}" for k, v in overrides.items()))
    return dict(overrides)
