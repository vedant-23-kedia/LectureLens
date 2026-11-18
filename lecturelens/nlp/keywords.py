"""Key terms for a lecture, used by OCR correction and by the notes.

KeyBERT scores candidate phrases by the cosine similarity of their embedding to
the whole document's embedding, so it surfaces terms that are *central to this
lecture* rather than merely frequent - which is what OCR correction needs: a
vocabulary of the technical words the lecturer actually uses.
"""

from __future__ import annotations

import logging
import re
from collections import Counter

log = logging.getLogger(__name__)

_MODEL = None

# Words that are common in speech but never the subject of a lecture. Kept
# short on purpose: an aggressive stop list would remove real terms.
FILLER_TERMS = {
    "okay", "right", "well", "now", "so", "just", "really", "actually",
    "thing", "things", "lot", "bit", "yes", "no", "yeah", "video", "guys",
}

_WORD = re.compile(r"[A-Za-z][A-Za-z'-]{2,}")


def extract_keywords(
    text: str,
    top_n: int = 30,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    device: str = "cpu",
    ngram_range: tuple[int, int] = (1, 2),
) -> list[tuple[str, float]]:
    """-> [(phrase, score)], most central first.

    Falls back to frequency ranking if KeyBERT or its model is unavailable, so
    OCR correction still gets a usable vocabulary on a machine without them.
    """
    if not text.strip():
        return []

    global _MODEL
    try:
        from keybert import KeyBERT

        if _MODEL is None:
            from sentence_transformers import SentenceTransformer

            log.info("loading KeyBERT embedder %s", model_name)
            _MODEL = KeyBERT(model=SentenceTransformer(model_name, device=device))

        pairs = _MODEL.extract_keywords(
            text,
            keyphrase_ngram_range=ngram_range,
            stop_words="english",
            top_n=top_n,
            use_mmr=True,       # diversify: 15 variants of one phrase is useless
            diversity=0.5,
        )
        return real_phrases(
            [(phrase, float(score)) for phrase, score in pairs], text)
    except Exception as exc:
        log.warning("KeyBERT unavailable (%s); falling back to frequency", exc)
        counts = Counter(
            word.lower() for word in _WORD.findall(text)
            if word.lower() not in FILLER_TERMS
        )
        total = sum(counts.values()) or 1
        return [(word, count / total) for word, count in counts.most_common(top_n)]


def is_contiguous_phrase(phrase: str, text: str) -> bool:
    """Does this multi-word phrase actually occur in the text?

    KeyBERT builds its candidates with a CountVectorizer that removes English
    stopwords *before* forming n-grams, so "refracting surfaces and mu is the
    relative refractive index" yields the bigram `surfaces mu`. The phrase was
    never said, never written and means nothing; it is an artefact of the
    stopword step. One physics lecture published `surfaces mu`, `case
    mirrors`, `example observing` and `concepts formulas` as its key terms.

    Requiring a multi-word term to appear contiguously removes exactly those
    and keeps the real ones - `relative refractive`, `principal axis`,
    `virtual image` - because a genuine term is a phrase people say whole.
    Single words are exempt: they cannot be straddling anything.
    """
    words = phrase.split()
    if len(words) < 2:
        return True
    joined = r"[\s\-]+".join(re.escape(word) for word in words)
    return re.search(r"\b" + joined + r"\b", text, re.IGNORECASE) is not None


def real_phrases(pairs, text: str) -> list[tuple[str, float]]:
    """Drop the candidates that the stopword step invented."""
    kept, dropped = [], []
    for phrase, score in pairs:
        (kept if is_contiguous_phrase(phrase, text) else dropped).append(
            (phrase, score))
    if dropped:
        log.debug("dropped %d phantom key term(s): %s", len(dropped),
                  ", ".join(p for p, _ in dropped[:6]))
    return kept


def vocabulary_from_text(text: str, min_length: int = 4) -> set[str]:
    """Distinct words in a span of transcript, lowercased."""
    return {
        word.lower() for word in _WORD.findall(text)
        if len(word) >= min_length and word.lower() not in FILLER_TERMS
    }
