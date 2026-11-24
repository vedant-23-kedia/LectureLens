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


#: British spellings, rewritten to the American form the dictionary knows.
#: pyspellchecker ships a US word list, so `labour`, `colonisers`, `centre`
#: and `analyse` are all "not words" to it. On a lecture whose board is
#: written in British English and whose transcript is Americanised by the
#: speech model, that turned the stage into a spelling converter: it
#: rewrote `Labour` to `Labor` and `Colonisers` to `Colonizers`, against
#: this module's own rule that the board's spelling is the deliberate one.
_BRITISH_FORMS = (
    (re.compile(r"our(s?)$"), r"or\1"),          # labour   -> labor
    # organise/organised/organiser/organisers/organisation/organisable
    (re.compile(r"is(e|ed|es|er|ers|ing|ation|ations|able)$"), r"iz\1"),
    (re.compile(r"ys(e|ed|es|ing)$"), r"yz\1"),  # analyse  -> analyze
    (re.compile(r"re(s?)$"), r"er\1"),           # centre   -> center
    (re.compile(r"ogue(s?)$"), r"og\1"),         # catalogue-> catalog
    (re.compile(r"ll(ed|ing|er|ers)$"), r"l\1"), # labelled -> labeled
)


def americanise(word: str) -> set[str]:
    """The American spellings of a British word, for a US-only dictionary."""
    out = set()
    for pattern, replacement in _BRITISH_FORMS:
        if pattern.search(word):
            out.add(pattern.sub(replacement, word))
    return out


def best_candidate(token: str, candidates: list[str], threshold: int,
                   process, fuzz, pool: int = 8):
    """The candidate to correct `token` to, or None.

    `fuzz.ratio` alone is not enough, because the commonest OCR failure on
    these boards is losing characters off the start of a line where the crop
    cut them. The board read:

        alled focal length
        lation between focal length and radius of curvature

    for "**C**alled" and "**Re**lation". `lation` scores 85.7 against
    *both* `location` and `relation` - the ratio is symmetric and cannot
    tell a missing prefix from a scattered mismatch - so `extractOne`
    returned whichever sorted first, and wrote `location` into a sentence
    about focal length.

    So ties are broken on containment: a candidate that contains the token
    whole is a word with its start or end missing, which is exactly what
    happened, and is preferred over one that merely shares letters.
    """
    matches = process.extract(token, candidates, scorer=fuzz.ratio,
                              score_cutoff=threshold, limit=pool)
    if not matches:
        return None

    def rank(match):
        candidate, score = match[0], match[1]
        return (token in candidate, candidate.endswith(token), score)

    candidate, score = max(matches, key=rank)[:2]
    return candidate, score


#: How much longer or shorter a candidate may be than the token without
#: needing to be explained by a missing edge. One character is a
#: substitution or a single dropped letter, which is ordinary OCR.
MAX_FREE_LENGTH_GAP = 1


def explained_by_a_lost_edge(token: str, candidate: str) -> bool:
    """Is the difference between these the kind OCR actually makes?

    The failure mode on these boards is characters lost from the start or
    end of a line, where the crop cut them: `ocal` for "focal", `ctors` for
    "factors", `AMERI` for "AMERICA". Those candidates begin or end with
    the token exactly.

    What OCR does *not* do is insert two characters into the middle of a
    word. `lation` was matched to `location` - but the board said
    "**Re**lation between focal length and radius of curvature", and
    `location` is not a truncation of anything there, it is the fuzzy
    matcher reaching across a gap it cannot see. Raising the score
    threshold does not separate these: at 88 this one dies along with eight
    genuine repairs, because `lation`/`location` scores 85.7 and
    `essure`/`pressure` scores the same.

    So a gap of more than one character has to be at an edge.
    """
    if abs(len(candidate) - len(token)) <= MAX_FREE_LENGTH_GAP:
        return True
    return (candidate.startswith(token) or candidate.endswith(token)
            or candidate in token)


def only_inflection(token: str, replacement: str) -> bool:
    """Do these two differ by nothing but a trailing `s`?

    `Smithfield` was "corrected" to `Smithfields` because the lecturer said
    the plural. A final `s` is grammar, and OCR that could read nine of ten
    characters did not invent the tenth - so the board's form stands.
    """
    return token != replacement and (
        token.rstrip("s") == replacement.rstrip("s"))


#: The suffixes that make a number an ordinal. A token starting with one,
#: directly after a digit, is the tail of "19th" or "1st" rather than a word.
_ORDINAL_SUFFIXES = ("th", "st", "nd", "rd")


def starts_mid_word(text: str, start: int) -> bool:
    """Is this token a fragment the tokeniser cut out of something longer?

    `_TOKEN` must begin with a letter, so "19th-century" is matched from the
    `t`: the token handed to the fuzzy match is "th-century", with the "19"
    left behind. Matching that against the transcript found "century" and
    the stage wrote it in - deleting "19th" from the board, seven times
    across one lecture, while recording it as a correction.

    A preceding **letter** always means a fragment. A preceding **digit**
    only counts when the token opens with an ordinal suffix, and that
    narrowness was bought: testing any preceding digit also threw away
    `1MPORED` -> `IMPORTED` and `1NDI` -> `INDIA`, where the digit is itself
    the misreading - OCR turning `I` into `1` is one of its commonest
    errors, and refusing to look at those costs more than it saves.
    """
    if start <= 0:
        return False
    previous = text[start - 1]
    if previous.isalpha() or previous == "_":
        return True
    if previous.isdigit():
        return text[start:start + 2].lower() in _ORDINAL_SUFFIXES
    return False


def looks_like_a_word(token: str, dictionary: set[str]) -> bool:
    """True if this token is already plausible and should be left alone.

    Three ways a token earns protection: it is a common function word, the
    lecturer said it somewhere in this lecture, or it is simply an English word.
    Possessives are protected too, since OCR rarely invents an apostrophe and
    fuzzy matching strips it ("Maker's" -> "Maker").

    Two more were added after auditing what the stage actually did. Of 51
    corrections across four lectures, 20 were on hyphenated tokens and all of
    those were wrong:

        Pre-modern       -> Premodern    (7 times)
        th-century       -> century      (7 times)
        self-sufficiency -> self-sufficient

    No dictionary stores compounds, so every hyphenated word on every board
    sailed past the guard and into the fuzzy match. Each part is checked
    separately instead. And a British spelling is checked in its American
    form, because the word list is American and the boards are not.
    """
    lowered = token.lower()
    if lowered in _PROTECTED or lowered in dictionary:
        return True
    if "'" in token:
        return True

    speller = english_words()

    def known(word: str) -> bool:
        if not word:
            return False
        if word in _PROTECTED or word in dictionary:
            return True
        if speller is None:
            return False
        # `in` on a SpellChecker tests its word-frequency dictionary.
        if word in speller or word.rstrip("s") in speller:
            return True
        return any(form in speller for form in americanise(word))

    if known(lowered):
        return True

    # A compound is a word when its parts are. Two-letter fragments do not
    # count, or "th-century" would protect itself on "century" alone - and
    # that fragment is the tokeniser's doing, not the board's.
    if "-" in lowered:
        parts = [p for p in lowered.split("-") if p]
        if parts and all(len(p) >= 3 and known(p) for p in parts):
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
            or starts_mid_word(text, start)
            or looks_like_a_word(token, dictionary)
        ):
            continue

        best = best_candidate(token.lower(), candidates, threshold,
                              process, fuzz)
        if not best:
            continue
        replacement, score = best
        if replacement == token.lower():
            continue
        if not explained_by_a_lost_edge(token.lower(), replacement):
            log.debug("left %r alone: %r is not a truncation of it",
                      token, replacement)
            continue
        if "-" in token and "-" not in replacement:
            # `ng-distance` -> `distance`. The board wrote a compound; a
            # candidate without the hyphen is a different, shorter word, and
            # swapping it in deletes whatever stood before the hyphen.
            log.debug("left %r alone: %r drops the compound", token, replacement)
            continue
        if only_inflection(token.lower(), replacement):
            # `Smithfield` -> `Smithfields`. Adding or dropping a final `s`
            # is grammar, not a misreading, and the board's own form is the
            # one that was written down deliberately.
            log.debug("left %r alone: %r differs only by inflection",
                      token, replacement)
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
