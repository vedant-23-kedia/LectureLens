"""Deterministic repairs to a summary, for the faults a prompt rule did not fix.

A prompt rule is a request. The animated history lecture is the proof: its
Hindi audio, translated, says "the late 80s and 90s", and the notes came back
with "the late 1980s and 1990s" - beside Stanley's 1871 expedition and the
fall of Spain, which places it in the 1880s and 1890s. A hundred years wrong,
in notes a student revises from. An explicit instruction not to complete a
partial date was added to the prompt, the lecture was regenerated, and the
model wrote 1980s again.

So this module exists for what the prompt cannot be relied on to do. The rule
it follows is narrow and it is the only rule that keeps it honest:

    **Repair towards the source, never towards a guess.**

Where the lecture said "the late 80s", the repair restores "the late 80s". It
does not decide that the 1880s were meant, even where the surrounding
sentences make it obvious - that would be this module inventing a century to
replace the model's invented century, and a confident repair is harder to
catch than a confident error. Restoring the lecture's own ambiguity is
faithful: a reader who needs the century can follow the timestamp back to the
video, which is the whole point of keeping the timeline.

What is deliberately not here: rewriting the sentences that mention the
recording ("the board emphasizes that Britain and France expanded"). That is a
register fault rather than a factual one, and cutting clauses out of generated
prose to fix how it reads risks leaving it ungrammatical - a worse outcome
than the fault. It is counted instead, by
lecturelens.evaluation.eval_notes.
"""

from __future__ import annotations

import logging
import re

log = logging.getLogger(__name__)

#: A four-digit year in the summary. The trailing boundary allows a plural
#: `s`, because "1980s" is the form that matters here and `\b1980\b` does not
#: match inside it - `s` is a word character, so the first version of this
#: found no years at all in the very sentence it was written for.
_YEAR = re.compile(r"\b(1[0-9]{3}|20[0-9]{2})(?=s?\b)")

#: How the source might have written the same decade without its century:
#: "80s", "80's", "'80s", "eighties". Built per call around the two digits in
#: question, because the question is always about one specific decade.
_DECADE_WORDS = {
    "00": ("hundreds",), "10": ("tens",), "20": ("twenties",),
    "30": ("thirties",), "40": ("forties",), "50": ("fifties",),
    "60": ("sixties",), "70": ("seventies",), "80": ("eighties",),
    "90": ("nineties",),
}


def _source_spelling(decade: str, source: str) -> str | None:
    """How the source writes this decade, if it writes it without a century.

    -> the source's own text for it ("80s"), or None when the source does not
    mention the decade in short form at all - in which case there is nothing
    to repair towards and the year is left alone to be reported.
    """
    for pattern in (rf"\b{decade}s\b", rf"\b{decade}'s\b", rf"'{decade}s\b"):
        match = re.search(pattern, source)
        if match:
            return match.group(0).lstrip("'")
    for word in _DECADE_WORDS.get(decade, ()):
        if re.search(rf"\b{word}\b", source, re.IGNORECASE):
            return f"{decade}s"
    return None


def restore_partial_dates(summary: str, source: str) -> tuple[str, list[str]]:
    """Put back the decade the lecture actually said.

    A four-digit year in the summary that the source never states, where the
    source *does* name that decade in two-digit form, is a century the model
    supplied. The year is replaced by the source's own wording.

    -> (repaired summary, the years that were replaced)

    A year the source does not mention in either form is left exactly as it
    is. It may be a fabrication and it may be a date the lecturer wrote on a
    board that OCR lost, and this module cannot tell those apart - so it does
    nothing and lets `ungrounded_numbers` report it to a person.
    """
    source_years = set(_YEAR.findall(source or ""))
    repaired = summary or ""
    replaced = []

    for year in dict.fromkeys(_YEAR.findall(repaired)):
        if year in source_years:
            continue
        spelling = _source_spelling(year[-2:], source or "")
        if not spelling:
            continue
        # "the late 1980s" -> "the late 80s", and bare "1980" -> "80s" too,
        # since a decade said aloud is what the source had either way.
        repaired = re.sub(rf"\b{year}s\b", spelling, repaired)
        repaired = re.sub(rf"\b{year}\b", spelling, repaired)
        replaced.append(year)

    if replaced:
        log.info("restored the lecture's own wording for %s",
                 ", ".join(replaced))
    return repaired, replaced
