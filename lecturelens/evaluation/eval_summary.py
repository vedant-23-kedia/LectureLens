"""Score generated notes against notes a person wrote.

The brief asks for ROUGE and BERTScore over TextRank, BART and the LLM, with
and without board content. The measurement only means something if the
reference was written independently, so this refuses to run against anything
it is not told is human-written: notes produced by the system being scored
would make the metric report self-consistency.

Two things about these numbers are worth stating wherever they are quoted.

**ROUGE punishes a different writing style.** It counts n-gram overlap, so a
summary that captures the content perfectly in other words scores badly.
Handwritten revision notes are terse - arrows, abbreviations, half sentences -
and the system writes prose, so the gap is partly a style difference and not a
quality one. BERTScore compares meaning through embeddings and is far less
sensitive to it, which is why both are reported and BERTScore leads.

**Granularity has to match.** A reference written per chapter-part cannot be
scored against per-section summaries one by one. Where the reference is
coarser, the system's sections inside that part are concatenated and the pair
scored as one, which is honest but gives fewer, larger samples - and a mean
over four parts carries error bars worth showing.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger(__name__)

#: ROUGE variants the brief asks for. 1 and 2 for n-gram overlap, L for the
#: longest common subsequence, which is less brittle about word order.
ROUGE_TYPES = ("rouge1", "rouge2", "rougeL")


@dataclass
class SummaryScore:
    """What one summariser scored against one set of references."""

    summariser: str
    pairs: int
    rouge: dict[str, float] = field(default_factory=dict)
    bertscore: dict[str, float] = field(default_factory=dict)
    per_pair: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "summariser": self.summariser,
            "pairs": self.pairs,
            "rouge": self.rouge,
            "bertscore": self.bertscore,
            "per_pair": self.per_pair,
        }


def load_reference(path: str | Path) -> dict:
    """Read a reference file and insist it says a person wrote it.

    The guard is deliberate. The one way to get a meaningless ROUGE score is
    to score the system against its own output, and that mistake is easy to
    make by accident - the cache is full of notes.json files with exactly the
    right shape.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not data.get("human_written"):
        raise ValueError(
            f"{path} is not marked human_written. A reference written by the "
            "system being scored measures self-consistency, not quality. If a "
            "person did write it, add \"human_written\": true."
        )
    if not data.get("sections"):
        raise ValueError(f"{path} has no sections")
    return data


def pair_up(reference: dict, notes: dict) -> list[tuple[str, str, str]]:
    """-> [(label, reference text, generated text)].

    A reference part names the section indices it covers, so a reference
    written per chapter-part lines up with per-section summaries by
    concatenating the sections inside it.
    """
    by_index = {s["index"]: s for s in notes.get("sections", [])}

    def own_index(key: str) -> list[int]:
        """The section a part refers to by its key, when it names no others.

        A key is only an index when the reference is written per section. A
        part written per chapter - "silk routes" - names its sections
        explicitly, and must not be pushed through int().
        """
        try:
            return [int(key)]
        except (TypeError, ValueError):
            return []

    pairs = []
    for key, part in reference["sections"].items():
        if isinstance(part, str):
            text, indices = part, own_index(key)
        else:
            text = part["text"]
            # Not dict.get(..., own_index(key)): the default is evaluated
            # eagerly, so a named part raised on int("silk routes") even
            # though it listed its sections.
            indices = part.get("sections")
            if indices is None:
                indices = own_index(key)

        generated = " ".join(
            (by_index[i].get("summary") or "").strip()
            for i in indices if i in by_index
        ).strip()
        if not generated:
            log.warning("no generated summary for reference part %s", key)
            continue
        pairs.append((str(key), text.strip(), generated))
    return pairs


def score_rouge(pairs: list[tuple[str, str, str]]) -> tuple[dict, list[dict]]:
    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(list(ROUGE_TYPES), use_stemmer=True)
    totals = {name: 0.0 for name in ROUGE_TYPES}
    per_pair = []
    for label, reference, generated in pairs:
        scores = scorer.score(reference, generated)
        row = {"part": label}
        for name in ROUGE_TYPES:
            value = scores[name].fmeasure
            totals[name] += value
            row[name] = round(value, 4)
        per_pair.append(row)
    n = max(1, len(pairs))
    return {name: round(total / n, 4) for name, total in totals.items()}, per_pair


def score_bertscore(pairs, model_type: str | None = None,
                    device: str = "cpu") -> dict:
    """Mean BERTScore F1.

    Reported alongside ROUGE and ahead of it: it compares embeddings rather
    than literal n-grams, so it does not punish a summary for saying the same
    thing in different words - which is most of what separates prose from
    handwritten revision notes.
    """
    from bert_score import score as bert_score

    references = [reference for _, reference, _ in pairs]
    candidates = [generated for _, _, generated in pairs]
    precision, recall, f1 = bert_score(
        candidates, references, lang="en", device=device,
        model_type=model_type, verbose=False, rescale_with_baseline=False,
    )
    return {
        "precision": round(float(precision.mean()), 4),
        "recall": round(float(recall.mean()), 4),
        "f1": round(float(f1.mean()), 4),
    }


def evaluate_summary(reference_path, notes_path, summariser: str = "unknown",
                     device: str = "cpu", skip_bertscore: bool = False
                     ) -> SummaryScore:
    reference = load_reference(reference_path)
    notes = json.loads(Path(notes_path).read_text(encoding="utf-8"))
    pairs = pair_up(reference, notes)
    if not pairs:
        raise SystemExit(
            f"nothing to score: no section of {notes_path} lines up with "
            f"{reference_path}"
        )

    rouge, per_pair = score_rouge(pairs)
    bert = {} if skip_bertscore else score_bertscore(pairs, device=device)
    return SummaryScore(
        summariser=summariser, pairs=len(pairs), rouge=rouge,
        bertscore=bert, per_pair=per_pair,
    )


def report(scores: list[SummaryScore], title: str = "SUMMARY QUALITY") -> str:
    lines = [title, "=" * len(title), ""]
    if not scores:
        return "\n".join(lines + ["no scores"])

    lines.append(f"{'summariser':14}{'pairs':>7}"
                 + "".join(f"{name:>10}" for name in ROUGE_TYPES)
                 + f"{'BERTScore':>12}")
    for score in scores:
        row = f"{score.summariser:14}{score.pairs:>7}"
        row += "".join(f"{score.rouge.get(n, 0) * 100:>9.1f}%"
                       for n in ROUGE_TYPES)
        f1 = score.bertscore.get("f1")
        row += f"{f1 * 100:>11.1f}%" if f1 is not None else f"{'-':>12}"
        lines.append(row)

    lines += [
        "",
        "ROUGE counts shared n-grams, so it reads low whenever the reference "
        "is written in a",
        "different register from the output - terse handwritten notes against "
        "generated prose,",
        "for instance. BERTScore compares meaning and is the fairer headline "
        "for that case.",
    ]
    return "\n".join(lines)
