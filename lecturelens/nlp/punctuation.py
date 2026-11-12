"""Punctuation restoration over a word timeline.

Auto-generated captions have no punctuation, and on YouTube they are also
perfectly contiguous - consecutive cues abut to the millisecond, so there are no
pauses to split on either. Punctuation restoration is therefore the *only*
sentence signal available for caption input, not an optional polish step.

This runs `oliverguhr/fullstop-punctuation-multilang-large` (an XLM-RoBERTa
token classifier) directly rather than through the `deepmultilingualpunctuation`
wrapper, for two reasons:

1. The wrapper passes `grouped_entities=` to transformers' pipeline, which
   recent versions removed, so it raises TypeError on install-current
   transformers.
2. Driving the model ourselves lets us pass our own word list in with
   `is_split_into_words=True` and read one label back per word. The word
   timeline is preserved by construction, so the fragile step of re-aligning
   rewritten text against the original words disappears entirely.

The model predicts, for each word, the punctuation that should follow it:
    '0' nothing   '.' full stop   ',' comma   '?' question   '-' dash   ':' colon
"""

from __future__ import annotations

import logging

from lecturelens.schema import TimedWord

log = logging.getLogger(__name__)

DEFAULT_MODEL = "oliverguhr/fullstop-punctuation-multilang-large"

# How a predicted label is written out. The dash label is dropped: mid-sentence
# dashes add noise to notes and carry no sentence-boundary information, which is
# what this stage exists to recover.
LABEL_TO_PUNCTUATION = {
    "0": "",
    ".": ".",
    ",": ",",
    "?": "?",
    "-": "",
    ":": ":",
}

SENTENCE_ENDERS = (".", "?", "!")

# XLM-R takes 512 positions. Windows are measured in words and kept well inside
# that, with an overlap whose predictions are discarded so no word is labelled
# from a position near a window edge where it lacks right-hand context.
WINDOW_WORDS = 150
OVERLAP_WORDS = 25


class Punctuator:
    """Restores punctuation and casing, one label per input word."""

    def __init__(self, model_name: str = DEFAULT_MODEL, device: str = "cpu"):
        self.model_name = model_name
        self.device = device
        self._model = None
        self._tokenizer = None

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        log.info("loading punctuation model %s on %s", self.model_name, self.device)
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForTokenClassification.from_pretrained(self.model_name)
        self._model.to(self.device)
        self._model.eval()
        self._torch = torch
        self._id2label = self._model.config.id2label

    def predict_labels(self, words: list[str]) -> list[str]:
        """-> one punctuation label per word, same length as `words`."""
        self._load()
        labels: list[str | None] = [None] * len(words)
        step = max(1, WINDOW_WORDS - 2 * OVERLAP_WORDS)

        for start in range(0, len(words), step):
            chunk = words[start : start + WINDOW_WORDS]
            if not chunk:
                break
            is_first = start == 0
            is_last = start + WINDOW_WORDS >= len(words)

            encoding = self._tokenizer(
                chunk,
                is_split_into_words=True,
                return_tensors="pt",
                truncation=True,
                max_length=512,
            )
            encoding = {k: v.to(self.device) for k, v in encoding.items()}
            with self._torch.no_grad():
                logits = self._model(**encoding).logits[0]
            predictions = logits.argmax(-1).tolist()

            # Only the middle of a window is trusted; the edges are relabelled
            # by the neighbouring window, which has context on both sides.
            trusted_low = 0 if is_first else OVERLAP_WORDS
            trusted_high = len(chunk) if is_last else WINDOW_WORDS - OVERLAP_WORDS

            word_ids = self._tokenizer(
                chunk, is_split_into_words=True, truncation=True, max_length=512
            ).word_ids()

            seen: set[int] = set()
            for token_index, word_index in enumerate(word_ids):
                # Label each word from its FIRST sub-token, the standard choice
                # for token classification over sub-word tokenizers.
                if word_index is None or word_index in seen:
                    continue
                seen.add(word_index)
                if not trusted_low <= word_index < trusted_high:
                    continue
                global_index = start + word_index
                if global_index >= len(words) or labels[global_index] is not None:
                    continue
                labels[global_index] = self._id2label[predictions[token_index]]

            if is_last:
                break

        missing = sum(1 for label in labels if label is None)
        if missing:
            log.debug("%d word(s) got no label; treated as unpunctuated", missing)
        return [label or "0" for label in labels]

    def apply(self, words: list[str], labels: list[str]) -> list[str]:
        """Attach punctuation and restore sentence-initial capitals."""
        out: list[str] = []
        start_of_sentence = True
        for word, label in zip(words, labels):
            text = word
            if start_of_sentence and text[:1].islower():
                text = text[0].upper() + text[1:]
            if text == "i":
                text = "I"

            punctuation = LABEL_TO_PUNCTUATION.get(label, "")
            text += punctuation
            start_of_sentence = punctuation in SENTENCE_ENDERS
            out.append(text)

        # A transcript that ends mid-sentence leaves a dangling fragment; close
        # it so the sentence splitter sees a complete final sentence.
        if out and not out[-1].endswith(SENTENCE_ENDERS):
            out[-1] = out[-1].rstrip(",:") + "."
        return out


def punctuate(
    words: list[TimedWord], model_name: str = DEFAULT_MODEL, device: str = "cpu"
) -> tuple[list[str], bool]:
    """Punctuate a word timeline.

    Returns the punctuated words - exactly as many as went in, so the caller's
    timings still line up one to one - and whether the model actually ran.
    """
    plain = [w.text for w in words]
    if not plain:
        return [], False

    try:
        punctuator = Punctuator(model_name=model_name, device=device)
        labels = punctuator.predict_labels(plain)
        restored = punctuator.apply(plain, labels)
    except Exception as exc:
        log.warning(
            "punctuation restoration failed (%s: %s); continuing without it",
            type(exc).__name__, exc,
        )
        return plain, False

    if len(restored) != len(plain):  # pragma: no cover - defensive
        log.error("punctuator returned %d words for %d; discarding",
                  len(restored), len(plain))
        return plain, False

    sentence_count = sum(
        1 for w in restored if w.endswith(SENTENCE_ENDERS)
    )
    log.info(
        "punctuation restored: %d sentence ending(s) over %d words",
        sentence_count, len(restored),
    )
    return restored, True
