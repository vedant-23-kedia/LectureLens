"""OCR accuracy: character and word error rate, before vs after correction.

The question Phase 3 has to answer is not "is the OCR good" but "does the
transcript-guided correction *help*". That needs the same frames scored twice -
raw OCR and corrected OCR - against the same hand transcriptions, so the
difference is attributable to the correction and nothing else.

CER is the headline number rather than WER because board text is short and
fragmentary: a single wrong character in a six-word line swings WER by 17% while
CER reflects the actual damage. Both are reported.

A correction that *raises* CER is worse than none at all, since it invents
content that was never on the board - so corrections are also counted as helped
or harmed, which an aggregate error rate can hide.

**One caveat on the correction numbers.** The transcriptions record the text
*visible in the preprocessed image*, clipped characters included, so that OCR
quality is measured apart from cropping and occlusion losses. That convention
structurally penalises the correction stage: where the lecturer's body hid the
first letter of "spherical", the truth says "pherical", and repairing it to
"spherical" scores as an error while being obviously right for a reader. On the
reference lecture four of the five corrections applied are repairs of exactly
this kind, which is why the stage can look net-negative on CER while improving
the notes. Read `boards_helped`/`boards_harmed` alongside the list of
corrections rather than the aggregate alone.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, asdict, field
from pathlib import Path

log = logging.getLogger(__name__)

_WS = re.compile(r"\s+")

#: Seconds a transcription's timestamp may differ from a board's and still be
#: the same board state. Keyframe moments move by a frame interval or two when
#: sampling changes; a different board state is tens of seconds away.
_TIME_TOLERANCE = 3.0


def normalise(text: str) -> str:
    """Collapse whitespace and lowercase, so layout differences are not errors.

    OCR returns one line per detected region and a human transcription runs
    them together; neither is wrong, so line breaks are not scored.
    """
    return _WS.sub(" ", (text or "").replace("\n", " ")).strip().lower()


def error_rates(reference: str, hypothesis: str) -> tuple[float, float]:
    """(CER, WER) for one pair, via jiwer when available."""
    reference, hypothesis = normalise(reference), normalise(hypothesis)
    if not reference:
        return (0.0, 0.0) if not hypothesis else (1.0, 1.0)

    try:
        import jiwer

        return (
            float(jiwer.cer(reference, hypothesis)),
            float(jiwer.wer(reference, hypothesis)),
        )
    except ImportError:
        log.warning("jiwer not installed; falling back to a local edit distance")
        cer = _levenshtein(reference, hypothesis) / max(1, len(reference))
        wer = _levenshtein(reference.split(), hypothesis.split()) / max(
            1, len(reference.split())
        )
        return min(1.0, cer), min(1.0, wer)


def _levenshtein(a, b) -> int:
    """Edit distance over strings or token lists."""
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, item_a in enumerate(a, 1):
        current = [i]
        for j, item_b in enumerate(b, 1):
            current.append(min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + (item_a != item_b),
            ))
        previous = current
    return previous[-1]


@dataclass
class OcrScore:
    n: int
    cer_before: float
    cer_after: float
    wer_before: float
    wer_after: float
    boards_helped: int = 0
    boards_harmed: int = 0
    boards_unchanged: int = 0
    corrections_applied: int = 0
    per_board: list[dict] = field(default_factory=list)

    @property
    def cer_delta(self) -> float:
        """Negative is an improvement."""
        return self.cer_after - self.cer_before

    def to_dict(self) -> dict:
        data = asdict(self)
        data["cer_delta"] = self.cer_delta
        return data

    def summary(self) -> str:
        direction = "better" if self.cer_delta < 0 else (
            "worse" if self.cer_delta > 0 else "unchanged"
        )
        return (
            f"CER {self.cer_before:.1%} -> {self.cer_after:.1%} ({direction}), "
            f"WER {self.wer_before:.1%} -> {self.wer_after:.1%}, n={self.n}"
        )


def evaluate_ocr(
    transcriptions_path: str | Path,
    readings_path: str | Path,
    text_only: bool = False,
) -> OcrScore:
    """Score cached ocr_correct.json against hand transcriptions.

    `text_only` scores just the regions the router sent to a text expert,
    against the hand-transcribed board text. The default scores the whole
    frame roll-up, equations and all.

    Both are worth reporting and neither alone is honest. The hand
    transcriptions are prose, so a caption the router mislabels as an equation
    comes back as LaTeX and counts as pure insertion - which is a real failure,
    but a *routing* failure, and letting it dominate CER hides whether the OCR
    itself improved. Scoring text against text isolates the reader; scoring
    everything shows what actually reaches the notes.
    """
    gold = json.loads(Path(transcriptions_path).read_text(encoding="utf-8"))
    truth = {entry["index"]: entry for entry in gold["transcriptions"]}

    readings = json.loads(Path(readings_path).read_text(encoding="utf-8"))["readings"]
    field = "text_content" if text_only else "content"

    # Match on timestamp, not index. A board's index shifts whenever keyframe
    # selection changes - adding the maximum-gap guarantee took the reference
    # lecture from 17 boards to 24, so gold entry 5 became board 6 - and an
    # index-keyed lookup then scores a transcription against a different board
    # entirely while looking like it worked. The timestamp identifies the board
    # state itself, which is what was transcribed.
    by_time = {round(float(r["timestamp"]), 1): r for r in readings}
    by_index = {r["index"]: r for r in readings}

    def find(entry: dict) -> dict | None:
        stamp = entry.get("timestamp")
        if stamp is not None:
            exact = by_time.get(round(float(stamp), 1))
            if exact is not None:
                return exact
            near = [
                r for r in readings
                if abs(float(r["timestamp"]) - float(stamp)) <= _TIME_TOLERANCE
            ]
            if near:
                return min(near, key=lambda r: abs(float(r["timestamp"]) - float(stamp)))
            return None
        return by_index.get(entry["index"])

    rows: list[dict] = []
    for index, entry in sorted(truth.items()):
        reading = find(entry)
        if reading is None:
            continue
        after = reading.get(field)
        if not isinstance(after, str):
            continue
        # `*_raw` is only written when the correction stage changed something,
        # so its absence means before == after.
        before = reading.get(f"{field}_raw", after)

        cer_before, wer_before = error_rates(entry["text"], before)
        cer_after, wer_after = error_rates(entry["text"], after)
        applied = (reading.get("correction") or {}).get("changed", 0)

        rows.append({
            "index": index,
            "timestamp": entry["timestamp"],
            "cer_before": round(cer_before, 4),
            "cer_after": round(cer_after, 4),
            "wer_before": round(wer_before, 4),
            "wer_after": round(wer_after, 4),
            "corrections": applied,
            "verdict": (
                "helped" if cer_after < cer_before - 1e-9
                else "harmed" if cer_after > cer_before + 1e-9
                else "unchanged"
            ),
        })

    if not rows:
        raise ValueError("no boards had both a transcription and a reading")

    def mean(key: str) -> float:
        return sum(row[key] for row in rows) / len(rows)

    return OcrScore(
        n=len(rows),
        cer_before=mean("cer_before"),
        cer_after=mean("cer_after"),
        wer_before=mean("wer_before"),
        wer_after=mean("wer_after"),
        boards_helped=sum(1 for r in rows if r["verdict"] == "helped"),
        boards_harmed=sum(1 for r in rows if r["verdict"] == "harmed"),
        boards_unchanged=sum(1 for r in rows if r["verdict"] == "unchanged"),
        corrections_applied=sum(r["corrections"] for r in rows),
        per_board=rows,
    )


def report(score: OcrScore, title: str = "OCR") -> str:
    lines = [f"{title}: {score.summary()}", ""]
    lines.append(
        f"  {score.corrections_applied} correction(s) applied: "
        f"{score.boards_helped} board(s) helped, {score.boards_harmed} harmed, "
        f"{score.boards_unchanged} unchanged"
    )
    lines.append("")
    lines.append(
        f"  {'board':>7}{'CER before':>12}{'CER after':>11}{'WER before':>12}"
        f"{'WER after':>11}{'fixes':>7}  verdict"
    )
    for row in score.per_board:
        lines.append(
            f"  {('#' + str(row['index'])):>7}{row['cer_before']:>12.1%}"
            f"{row['cer_after']:>11.1%}{row['wer_before']:>12.1%}"
            f"{row['wer_after']:>11.1%}{row['corrections']:>7}  {row['verdict']}"
        )
    return "\n".join(lines)
