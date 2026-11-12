"""Turning a raw transcript into clean, timed sentences.

Auto-generated captions look like this:

    so the derivative of | x squared is just | two x um and that's | the power rule

No punctuation, no sentence boundaries, and timings only at chunk level. The
notes and the Phase 4 discourse router both need *sentences* with honest start
and end times, so this module runs four steps over a word-level timeline:

    1. flatten    segments -> TimedWords (interpolating times when the source
                  only gave chunk-level timings)
    2. fillers    drop disfluencies as whole tokens, before punctuation, so the
                  punctuation model does not have to reason about "um"
    3. punctuate  restore punctuation and casing, re-aligning each output word
                  to the input word it came from so no timing is lost
    4. split      spaCy sentence boundaries, mapped back through character
                  offsets to word indices, and so to times

Step 3 is the one that can fail (the punctuation model may drop or merge
words), so alignment is checked and falls back to pause-based splitting rather
than inventing timings.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from lecturelens.schema import Sentence, TimedWord, TranscriptSegment

log = logging.getLogger(__name__)

_WORD_CHARS = re.compile(r"[^\w']+", re.UNICODE)

# Fillers that are never anything but disfluencies - always safe to drop.
SAFE_FILLERS = ("um", "uh", "erm", "hmm", "mhm", "uhh", "umm", "er", "ah")

# Fillers that are also ordinary words. In a maths lecture "like" appears in
# "like terms", "so" in "so we get", "right" in "right-hand side" - so these are
# only dropped when they stand alone as an aside, i.e. next to a real pause.
CONTEXTUAL_FILLERS = ("like", "you know", "i mean", "sort of", "kind of", "basically")

# A gap this long between words marks a real pause in speech.
PAUSE_SECONDS = 0.45


def normalize(word: str) -> str:
    """Lowercase, strip punctuation - the form used for matching and alignment."""
    return _WORD_CHARS.sub("", word.lower())


# ------------------------------------------------------------------ 1. flatten

def to_timed_words(segments: list[TranscriptSegment]) -> list[TimedWord]:
    """Flatten segments into one word timeline.

    When the source gave word timestamps (Whisper) they are used as-is. For
    caption chunks the segment's duration is divided across its words in
    proportion to their character length, which tracks speech better than an
    equal split because longer words take longer to say. Those words are marked
    `exact=False`.
    """
    words: list[TimedWord] = []
    for seg in segments:
        if seg.words:
            words.extend(seg.words)
            continue

        tokens = seg.text.split()
        if not tokens:
            continue
        weights = [max(1, len(t)) for t in tokens]
        total = sum(weights)
        duration = max(seg.duration, 0.1)
        cursor = seg.start
        for token, weight in zip(tokens, weights):
            span = duration * weight / total
            words.append(
                TimedWord(
                    text=token,
                    start=cursor,
                    end=min(cursor + span, seg.end),
                    exact=False,
                )
            )
            cursor += span
    return words


# ------------------------------------------------------------------ 2. fillers

def remove_fillers(
    words: list[TimedWord],
    safe: tuple[str, ...] = SAFE_FILLERS,
    contextual: tuple[str, ...] = CONTEXTUAL_FILLERS,
    pause_seconds: float = PAUSE_SECONDS,
) -> tuple[list[TimedWord], int]:
    """Drop disfluencies, returning the surviving words and how many went.

    Contextual fillers are only dropped when a pause sits on either side, which
    is what distinguishes the aside "...,  like,  so if we..." from the content
    word in "collect like terms".
    """
    safe_set = {normalize(f) for f in safe}
    # Longest phrase first so "you know" is tried before "know".
    contextual_phrases = sorted(
        ([normalize(w) for w in phrase.split()] for phrase in contextual),
        key=len,
        reverse=True,
    )

    kept: list[TimedWord] = []
    removed = 0
    i = 0
    while i < len(words):
        token = normalize(words[i].text)
        if not token:
            i += 1
            continue

        if token in safe_set:
            removed += 1
            i += 1
            continue

        matched = 0
        for phrase in contextual_phrases:
            n = len(phrase)
            if [normalize(w.text) for w in words[i : i + n]] != phrase:
                continue
            gap_before = (
                words[i].start - words[i - 1].end if i > 0 else pause_seconds
            )
            gap_after = (
                words[i + n].start - words[i + n - 1].end
                if i + n < len(words)
                else pause_seconds
            )
            if gap_before >= pause_seconds or gap_after >= pause_seconds:
                matched = n
            break

        if matched:
            removed += matched
            i += matched
            continue

        kept.append(words[i])
        i += 1

    if removed:
        log.info("removed %d filler token(s) of %d words", removed, len(words))
    return kept, removed


# ---------------------------------------------------------------- 3. punctuate

@dataclass
class PunctuationResult:
    words: list[str]            # punctuated, same length as `times`
    times: list[TimedWord]      # the timed word each punctuated word came from
    aligned: bool               # False if punctuation is absent or untrusted


def already_punctuated(words: list[TimedWord], min_per_words: float = 40.0) -> bool:
    """True if the source text already carries sentence punctuation.

    Whisper punctuates its own output, so running the restoration model over it
    costs a minute and risks double-punctuating. Captions do not, so the
    distinction has to be made from the text rather than assumed from the route.
    The test is the rate of sentence-ending marks: English prose runs about one
    per 15-20 words, so anything rarer than one per 40 is treated as unpunctuated.
    """
    if not words:
        return False
    enders = sum(1 for w in words if w.text.rstrip().endswith((".", "?", "!")))
    if enders == 0:
        return False
    return len(words) / enders <= min_per_words


def restore_punctuation(
    words: list[TimedWord], model_name: str, device: str = "cpu"
) -> PunctuationResult:
    """Add punctuation and casing, keeping every word's timing.

    The model is fed our own word list and returns one label per word, so the
    timeline is preserved by construction - there is no rewritten string to
    re-align. See nlp/punctuation.py.
    """
    from lecturelens.nlp.punctuation import punctuate

    restored, ok = punctuate(words, model_name=model_name, device=device)
    return PunctuationResult(restored, list(words), aligned=ok)


# -------------------------------------------------------------------- 4. split

def split_sentences(
    result: PunctuationResult,
    spacy_model: str = "en_core_web_sm",
    max_sentence_seconds: float = 30.0,
    pause_seconds: float = PAUSE_SECONDS,
) -> list[Sentence]:
    """Split into sentences and read each one's times off its words.

    Sentence boundaries come from spaCy when the text is punctuated. Boundaries
    are mapped back to word indices through character offsets, so a sentence's
    start is its first word's start and its end is its last word's end - never
    an interpolation.
    """
    if not result.words:
        return []

    if not result.aligned:
        return _split_on_pauses(result.times, pause_seconds, max_sentence_seconds)

    text, spans = _join_with_spans(result.words)
    boundaries = _spacy_sentence_spans(text, spacy_model)
    if boundaries is None:
        return _split_on_pauses(result.times, pause_seconds, max_sentence_seconds)

    sentences: list[Sentence] = []
    for char_start, char_end in boundaries:
        indices = [
            i for i, (s, e) in enumerate(spans) if s < char_end and char_start < e
        ]
        if not indices:
            continue
        body = text[char_start:char_end].strip()
        if not body:
            continue
        for piece in _enforce_max_duration(
            body, indices, result.times, max_sentence_seconds
        ):
            sentences.append(piece)

    for i, sentence in enumerate(sentences):
        sentence.index = i
    log.info("split into %d sentences", len(sentences))
    return sentences


def _join_with_spans(words: list[str]) -> tuple[str, list[tuple[int, int]]]:
    """Join words with single spaces, recording each word's character span."""
    parts: list[str] = []
    spans: list[tuple[int, int]] = []
    cursor = 0
    for word in words:
        spans.append((cursor, cursor + len(word)))
        parts.append(word)
        cursor += len(word) + 1
    return " ".join(parts), spans


_SPACY_CACHE: dict[str, object] = {}


def _spacy_sentence_spans(text: str, model_name: str) -> list[tuple[int, int]] | None:
    """Character spans of each sentence, or None if spaCy is unavailable."""
    nlp = _SPACY_CACHE.get(model_name)
    if nlp is None:
        try:
            import spacy
        except ImportError:
            log.warning("spaCy not installed; falling back to pause-based splitting")
            return None
        try:
            # Only the parser is needed for boundaries; disabling the rest makes
            # this several times faster on a full lecture.
            nlp = spacy.load(model_name, disable=["ner", "lemmatizer", "attribute_ruler"])
        except OSError:
            log.warning(
                "spaCy model %s not downloaded (python -m spacy download %s); "
                "falling back to pause-based splitting",
                model_name, model_name,
            )
            return None
        _SPACY_CACHE[model_name] = nlp

    # Lectures are long; raise the limit rather than crash on a 15-minute one.
    nlp.max_length = max(getattr(nlp, "max_length", 1_000_000), len(text) + 1000)
    doc = nlp(text)
    return [(sent.start_char, sent.end_char) for sent in doc.sents]


def _enforce_max_duration(
    body: str,
    indices: list[int],
    times: list[TimedWord],
    max_seconds: float,
) -> list[Sentence]:
    """Break a very long 'sentence' at its biggest pause.

    Punctuation models sometimes run a whole minute of speech together. A
    one-minute sentence is useless both as a note and as a router input, so it
    is cut at the longest internal pause, recursively.
    """
    word_times = [times[i] for i in indices if i < len(times)]
    if not word_times:
        return []

    start, end = word_times[0].start, word_times[-1].end
    if end - start <= max_seconds or len(word_times) < 8:
        return [Sentence(text=body, start=start, end=end)]

    gaps = [
        (word_times[i + 1].start - word_times[i].end, i)
        for i in range(2, len(word_times) - 3)
    ]
    if not gaps:
        return [Sentence(text=body, start=start, end=end)]

    _, cut = max(gaps)
    tokens = body.split()
    if len(tokens) != len(word_times):
        # Token counts drifted; keep it whole rather than mis-slice the text.
        return [Sentence(text=body, start=start, end=end)]

    left = " ".join(tokens[: cut + 1])
    right = " ".join(tokens[cut + 1 :])
    return _enforce_max_duration(
        left, indices[: cut + 1], times, max_seconds
    ) + _enforce_max_duration(right, indices[cut + 1 :], times, max_seconds)


def _split_on_pauses(
    words: list[TimedWord], pause_seconds: float, max_seconds: float
) -> list[Sentence]:
    """Fallback splitter: cut on silence instead of punctuation.

    Used when punctuation restoration or spaCy is unavailable. Pauses are a
    weaker signal than punctuation but they are real and they never corrupt a
    timestamp.
    """
    if not words:
        return []

    real_pauses = sum(
        1 for i in range(len(words) - 1)
        if words[i + 1].start - words[i].end >= pause_seconds
    )
    if real_pauses == 0:
        # YouTube auto-captions abut to the millisecond, so interpolated word
        # times contain no silence at all. Without punctuation there is then no
        # sentence signal whatsoever and sections degrade to fixed-length
        # blocks - say so loudly rather than let it look like real structure.
        log.error(
            "no punctuation and no pauses in the timeline: sentences will be "
            "arbitrary %.0fs blocks, not real sentence boundaries. "
            "Fix punctuation restoration for usable output.",
            max_seconds,
        )
    else:
        log.info("splitting on pauses (>= %.2fs, %d found)", pause_seconds, real_pauses)

    sentences: list[Sentence] = []
    buffer: list[TimedWord] = []

    def flush() -> None:
        if not buffer:
            return
        sentences.append(
            Sentence(
                text=" ".join(w.text for w in buffer),
                start=buffer[0].start,
                end=buffer[-1].end,
                meta={"split": "pause"},
            )
        )

    for i, word in enumerate(words):
        buffer.append(word)
        gap = words[i + 1].start - word.end if i + 1 < len(words) else 0.0
        too_long = buffer[-1].end - buffer[0].start >= max_seconds
        if (gap >= pause_seconds and len(buffer) >= 4) or too_long:
            flush()
            buffer = []
    flush()

    for i, sentence in enumerate(sentences):
        sentence.index = i
    return sentences


# ----------------------------------------------------------------- entry point

def clean_transcript(
    segments: list[TranscriptSegment],
    config,
    device: str = "cpu",
) -> tuple[list[Sentence], dict]:
    """Run the whole cleaning stage. Returns sentences plus a stats dict."""
    words = to_timed_words(segments)
    exact = sum(1 for w in words if w.exact)
    log.info(
        "%d words from %d segments (%d with exact timings)",
        len(words), len(segments), exact,
    )
    if not words:
        return [], {"words": 0, "sentences": 0}

    removed = 0
    if config.get("cleaning.remove_fillers", True):
        words, removed = remove_fillers(
            words,
            safe=tuple(config.get("cleaning.fillers_safe", SAFE_FILLERS)),
            contextual=tuple(
                config.get("cleaning.fillers_contextual", CONTEXTUAL_FILLERS)
            ),
            pause_seconds=config.get("cleaning.pause_seconds", PAUSE_SECONDS),
        )

    source_punctuated = already_punctuated(words)
    if source_punctuated:
        # Whisper's own punctuation, kept as-is.
        log.info("source is already punctuated; skipping restoration")
        punctuated = PunctuationResult([w.text for w in words], words, aligned=True)
    elif config.get("cleaning.restore_punctuation", True):
        punctuated = restore_punctuation(
            words,
            model_name=config.get("cleaning.punctuation_model"),
            device=device,
        )
    else:
        punctuated = PunctuationResult([w.text for w in words], words, aligned=False)

    sentences = split_sentences(
        punctuated,
        spacy_model=config.get("cleaning.spacy_model", "en_core_web_sm"),
        max_sentence_seconds=config.get("cleaning.max_sentence_seconds", 30.0),
        pause_seconds=config.get("cleaning.pause_seconds", PAUSE_SECONDS),
    )

    stats = {
        "segments": len(segments),
        "words": len(words),
        "words_exact_timing": exact,
        "fillers_removed": removed,
        "source_punctuated": source_punctuated,
        "punctuation_restored": punctuated.aligned and not source_punctuated,
        "sentences": len(sentences),
        "mean_sentence_seconds": round(
            sum(s.duration for s in sentences) / len(sentences), 2
        ) if sentences else 0.0,
    }
    return sentences, stats
