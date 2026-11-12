"""Correcting OCR with the transcript as a language model.

This is the cross-modal idea at the centre of the project: the two modalities
fail in *different* ways, so each can repair the other.

OCR of a board misreads shapes - "Refractiom", "fecal length", "μ" as "u". It has
no idea what the lecture is about. But the lecturer said those same words aloud
seconds earlier, and speech recognition got them right because it had acoustic
and language evidence. So the transcript around a frame's timestamp is a
near-perfect vocabulary for correcting that frame's OCR.

The method:

    1. collect candidate words spoken within `vocab_window_seconds` of the frame
    2. add the lecture's KeyBERT terms, which catches a term defined early and
       written on the board much later
    3. for each OCR token that is not already a real word, find the closest
       candidate by edit distance (rapidfuzz) and swap it in above a threshold

Being conservative matters more than coverage. A wrong "correction" invents
content that was never on the board, which is worse than leaving a visible typo,
so tokens that already look like words are left alone, LaTeX is never touched,
and every change is recorded so the effect can be measured (CER before vs after)
rather than assumed.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, asdict, field

log = logging.getLogger(__name__)

# Inside these, characters are syntax rather than spelling.
_LATEX_SPAN = re.compile(r"\\[a-zA-Z]+|\$[^$]*\$|\{[^{}]*\}")
_TOKEN = re.compile(r"[A-Za-z][A-Za-z'-]*")

# Short, very common words that OCR rarely mangles and fuzzy matching easily
# ruins ("of" -> "if", "the" -> "she").
_PROTECTED = {
    "the", "a", "an", "and", "or", "of", "to", "in", "is", "are", "was", "be",
    "for", "on", "at", "by", "it", "as", "we", "if", "so", "no", "not", "can",
}


@dataclass
class Correction:
    """One applied swap, kept so the stage can be audited and measured."""

    original: str
    corrected: str
    score: float
    source: str          # "transcript_window" | "keyword"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class CorrectionResult:
    text: str
    corrections: list[Correction] = field(default_factory=list)
    vocabulary_size: int = 0

    @property
    def changed(self) -> int:
        return len(self.corrections)

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "corrections": [c.to_dict() for c in self.corrections],
            "vocabulary_size": self.vocabulary_size,
            "changed": self.changed,
        }


def build_vocabulary(
    sentences,
    timestamp: float,
    window_seconds: float = 60.0,
    keywords: list[str] | None = None,
    min_length: int = 4,
) -> tuple[set[str], set[str]]:
    """Candidate words for correcting a frame at `timestamp`.

    Returns (near-in-time words, lecture-wide keyword words) separately so a
    correction can record which evidence supported it - a word the lecturer said
    *at that moment* is stronger evidence than one from the whole lecture.
    """
    from lecturelens.nlp.keywords import vocabulary_from_text

    nearby_text = " ".join(
        s.text for s in sentences
        if s.end >= timestamp - window_seconds and s.start <= timestamp + window_seconds
    )
    nearby = vocabulary_from_text(nearby_text, min_length=min_length)

    keyword_words: set[str] = set()
    for phrase in keywords or []:
        for word in _TOKEN.findall(phrase):
            if len(word) >= min_length:
                keyword_words.add(word.lower())

    return nearby, keyword_words - nearby


_SPELLER = None
_SPELLER_TRIED = False


def english_words():
    """A real English dictionary, or None if pyspellchecker is unavailable.

    Without one, correction has no way to tell a genuine word it has not heard
    in the transcript from an OCR error. That gap produced real damage on the
    first run - "moves" became "move", "toward" became "towards" - because the
    only vocabulary on hand was the local transcript window, and any word
    missing from it looked broken. Those are not OCR errors; they are correct
    board text being rewritten, which is the one failure this stage must not
    have.
    """
    global _SPELLER, _SPELLER_TRIED
    if _SPELLER_TRIED:
        return _SPELLER
    _SPELLER_TRIED = True
    try:
        from spellchecker import SpellChecker

        _SPELLER = SpellChecker()
        log.debug("English dictionary loaded for OCR correction")
    except ImportError:
        log.warning(
            "pyspellchecker not installed; OCR correction can only protect words "
            "the lecturer said, and may rewrite correct board text"
        )
        _SPELLER = None
    return _SPELLER


def looks_like_a_word(token: str, dictionary: set[str]) -> bool:
    """True if this token is already plausible and should be left alone.

    Three ways a token earns protection: it is a common function word, the
    lecturer said it somewhere in this lecture, or it is simply an English word.
    Possessives are protected too, since OCR rarely invents an apostrophe and
    fuzzy matching strips it ("Maker's" -> "Maker").
    """
    lowered = token.lower()
    if lowered in _PROTECTED or lowered in dictionary:
        return True
    if "'" in token:
        return True

    speller = english_words()
    if speller is not None:
        # `in` on a SpellChecker tests its word-frequency dictionary.
        if lowered in speller or lowered.rstrip("s") in speller:
            return True
    return False


def correct_text(
    text: str,
    nearby: set[str],
    keyword_words: set[str] | None = None,
    threshold: int = 82,
    min_token_length: int = 4,
    protect_latex: bool = True,
    dictionary: set[str] | None = None,
) -> CorrectionResult:
    """Fuzzy-match OCR tokens against the spoken vocabulary and fix them."""
    try:
        from rapidfuzz import fuzz, process
    except ImportError:  # pragma: no cover - dependency guard
        log.warning("rapidfuzz not installed; OCR correction skipped")
        return CorrectionResult(text=text)

    if not text.strip():
        return CorrectionResult(text=text, vocabulary_size=len(nearby))

    keyword_words = keyword_words or set()
    dictionary = dictionary if dictionary is not None else (nearby | keyword_words)
    candidates = sorted(nearby | keyword_words)
    if not candidates:
        return CorrectionResult(text=text, vocabulary_size=0)

    protected_spans: list[tuple[int, int]] = []
    if protect_latex:
        protected_spans = [m.span() for m in _LATEX_SPAN.finditer(text)]

    def inside_latex(start: int, end: int) -> bool:
        return any(s <= start and end <= e for s, e in protected_spans)

    corrections: list[Correction] = []
    out: list[str] = []
    cursor = 0

    for match in _TOKEN.finditer(text):
        token = match.group()
        start, end = match.span()

        if (
            len(token) < min_token_length
            or inside_latex(start, end)
            or looks_like_a_word(token, dictionary)
        ):
            continue

        best = process.extractOne(
            token.lower(), candidates, scorer=fuzz.ratio, score_cutoff=threshold
        )
        if not best:
            continue
        replacement, score, _ = best
        if replacement == token.lower():
            continue

        # Preserve the original capitalisation pattern so headings stay headings.
        if token.isupper():
            replacement = replacement.upper()
        elif token[0].isupper():
            replacement = replacement.capitalize()

        out.append(text[cursor:start])
        out.append(replacement)
        cursor = end
        corrections.append(
            Correction(
                original=token,
                corrected=replacement,
                score=float(score),
                source="transcript_window" if replacement.lower() in nearby
                else "keyword",
            )
        )

    out.append(text[cursor:])
    corrected = "".join(out)

    if corrections:
        log.info(
            "corrected %d token(s): %s",
            len(corrections),
            ", ".join(f"{c.original}->{c.corrected}" for c in corrections[:6]),
        )
    return CorrectionResult(
        text=corrected,
        corrections=corrections,
        vocabulary_size=len(candidates),
    )


def correct_board_text(
    text: str,
    sentences,
    timestamp: float,
    config,
    keywords: list[str] | None = None,
) -> CorrectionResult:
    """Config-driven entry point used by the pipeline stage.

    Candidates for a replacement come from the *local* transcript window, but
    the protected dictionary is the *whole* lecture: a word the lecturer said at
    any point is real board vocabulary and must not be rewritten just because
    they did not repeat it near this frame.
    """
    from lecturelens.nlp.keywords import vocabulary_from_text

    nearby, keyword_words = build_vocabulary(
        sentences,
        timestamp,
        window_seconds=config.get("ocr_correction.vocab_window_seconds", 60),
        keywords=keywords,
        min_length=config.get("ocr_correction.min_token_length", 4),
    )
    whole_lecture = vocabulary_from_text(
        " ".join(s.text for s in sentences),
        min_length=config.get("ocr_correction.min_token_length", 4),
    )
    return correct_text(
        text,
        nearby=nearby,
        keyword_words=keyword_words,
        threshold=config.get("ocr_correction.fuzzy_threshold", 82),
        min_token_length=config.get("ocr_correction.min_token_length", 4),
        protect_latex=config.get("ocr_correction.protect_latex", True),
        dictionary=whole_lecture | nearby | keyword_words,
    )
