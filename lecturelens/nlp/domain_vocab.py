"""Building a domain prompt for the speech expert.

A general-purpose ASR model has no idea what the lecture is about, so it falls
back on everyday words that sound similar. On the reference lecture, Whisper
`small.en` produced:

    "the entire chapter of Reoptics, important for J, Neat as well as Boats"

for what was actually "Ray Optics ... JEE, NEET ... boards". The audio is fine;
the model simply has no reason to prefer an exam acronym over a common noun.

Whisper accepts an `initial_prompt`, which conditions decoding as though that
text preceded the audio. Giving it the subject vocabulary fixes those terms at
no extra cost - same decode time, no fine-tuning. The vocabulary comes from
metadata we already fetch (title and tags), so nothing has to be typed per
lecture.

This is also why slowing the audio down would not help: the errors are a
language-model problem, not a timing or clarity problem. Stretched audio is
further from what Whisper was trained on, so it decodes worse, not better.
"""

from __future__ import annotations

import logging
import re

log = logging.getLogger(__name__)

# Tag lists are repetitive SEO text ("ray optics class 12", "ray optics class 12
# physics", ...). These words carry no subject information and only crowd out
# the terms that do.
STOP_PHRASES = {
    "one shot", "quick revision", "rapid revision", "in minutes", "full chapter",
    "important questions", "important topics", "tricks", "live session",
    "crash course", "complete chapter", "class", "lecture", "video", "free",
}

_PUNCT = re.compile(r"[^\w\s'&-]+")
_SPACE = re.compile(r"\s+")

MAX_PROMPT_CHARS = 420   # Whisper truncates a long prompt; keep it dense


def _normalise(text: str) -> str:
    text = _PUNCT.sub(" ", text)
    return _SPACE.sub(" ", text).strip()


def phrases_from_metadata(metadata: dict) -> list[str]:
    """Pick out distinct subject phrases from the title, tags and chapters.

    Chapter titles are the richest source when present: a creator writing
    "Total internal reflection" or "Lens formula and magnification" is naming
    the exact technical terms the lecture uses.
    """
    candidates: list[str] = []

    title = _normalise(metadata.get("title", ""))
    if title:
        # Titles are often "Topic | Exam | Class | Teacher"; keep the parts.
        candidates.extend(part.strip() for part in re.split(r"[|\-–—]", title))

    for chapter in metadata.get("chapters") or []:
        heading = _normalise(chapter.get("title", ""))
        if heading:
            candidates.append(heading)

    for tag in metadata.get("tags") or []:
        candidates.append(_normalise(tag))

    seen: set[str] = set()
    phrases: list[str] = []
    for candidate in candidates:
        candidate = candidate.strip()
        if len(candidate) < 3:
            continue
        lowered = candidate.lower()
        if lowered in STOP_PHRASES or lowered in seen:
            continue
        # Drop a phrase already wholly contained in one we kept, which is what
        # SEO tag lists are full of.
        if any(lowered in kept.lower() for kept in phrases):
            continue
        phrases = [p for p in phrases if p.lower() not in lowered]
        seen.add(lowered)
        phrases.append(candidate)

    return phrases


def build_prompt(metadata: dict, extra_terms: list[str] | None = None) -> str:
    """-> an initial_prompt string for Whisper, or '' if there is nothing useful.

    Written as a sentence rather than a keyword list because `initial_prompt` is
    treated as preceding transcript text: natural prose conditions the decoder
    the way real context would, and also nudges it to keep punctuating.
    """
    phrases = phrases_from_metadata(metadata)
    if extra_terms:
        phrases.extend(t for t in extra_terms if t not in phrases)
    if not phrases:
        return ""

    prompt = ""
    for phrase in phrases:
        candidate = f"{prompt}, {phrase}" if prompt else phrase
        if len(candidate) > MAX_PROMPT_CHARS:
            break
        prompt = candidate

    prompt = f"This lecture covers {prompt}."
    log.info("domain prompt (%d chars): %s", len(prompt), prompt[:160])
    return prompt
