"""Notes expert: turning a fused section into something a student can revise from.

Three summarisers, compared rather than chosen:

- **TextRank** - the baseline. Extractive: it ranks the lecturer's own sentences
  by centrality in a similarity graph and keeps the top few. It cannot invent
  anything, which makes it a useful floor and a useful control.
- **BART** - abstractive. Rewrites rather than selects, so it reads better and
  can say something the lecturer never said. That risk is the point of
  measuring it against the baseline instead of assuming it wins.
- **LLM** - optional, off unless a key is configured. The brief gives it both
  the transcript and the board content.

The reason this expert takes a *fused* section rather than raw text is that
Phases 4 and 5 already did work that a summariser would otherwise throw away:

- off-topic sentences are flagged, so the sponsor read does not get summarised
  as physics
- exam hints are flagged, so they can be surfaced verbatim rather than
  paraphrased into vagueness - a hint rewritten is a hint lost
- board items carry a trust level, so a low-confidence OCR reading can be shown
  as uncertain instead of asserted
- cross-modal links say which board item "this formula" referred to

Summarising only the on-topic speech and presenting the rest structurally is
what makes the output notes rather than a shorter transcript.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, asdict, field

from lecturelens.experts.base import Expert, ExpertOutput

log = logging.getLogger(__name__)

#: Board labels whose content is text a reader can read directly.
_TEXT_LABELS = ("printed", "handwriting")

_WORDS = re.compile(r"[A-Za-z][A-Za-z'-]{1,}")


#: A social handle, a site, an @mention - attribution burned into the slide
#: rather than anything taught. Recurrence alone will not catch these: OCR
#: reads the same watermark differently on each frame ("shreyas_vedantu",
#: "shreyas_ved"), which splits the count, and gap-filled keyframes capture
#: the same slide repeatedly, so genuine content recurs too. The shape is the
#: reliable signal, and it generalises - the calculus lecture carries
#: "http://ilectureonline.com" on every board.
_ATTRIBUTION = re.compile(
    r"""^\s*(?:
          @[\w.]+                        # @handle
        | [\w.]*_[\w.]*                  # one token with an underscore
        | (?:https?://|www\.)\S+         # a URL
        | \S+\.(?:com|org|net|in|edu)\b\S*
    )\s*$""",
    re.IGNORECASE | re.VERBOSE,
)


def is_attribution(text: str) -> bool:
    """True if every line of this block is a handle, site or @mention."""
    lines = [ln for ln in str(text).splitlines() if ln.strip()]
    return bool(lines) and all(_ATTRIBUTION.match(ln) for ln in lines)


def strip_attribution(text: str) -> str:
    """Drop handle and site lines from a block, keeping the rest.

    Rejecting the whole block is too blunt: the watermark usually sits in the
    corner of a slide whose heading and body are real content, so discarding
    the block to lose the handle loses the slide with it.
    """
    kept = [
        ln for ln in str(text).splitlines()
        if not (ln.strip() and _ATTRIBUTION.match(ln))
    ]
    return "\n".join(kept).strip()


def normalise_board_line(text: str) -> str:
    """A comparable form of a board line, for spotting repeats across boards."""
    return " ".join(str(text).lower().split())


def find_boilerplate(sections: list[dict], min_share: float = 0.4) -> frozenset[str]:
    """Board lines that recur across most boards of the lecture.

    A presenter's handle sits on every slide and a watermark on every frame.
    Both are read faithfully by OCR and are furniture, not content. Detecting
    them by recurrence is general - it needs no list of known watermarks - and
    it cannot mistake a line the lecturer wrote once for boilerplate.
    """
    from collections import Counter

    seen: Counter = Counter()
    boards = set()
    for section in sections:
        for item in section.get("board_items", []):
            content = item.get("content")
            if item.get("label") not in _TEXT_LABELS or not isinstance(content, str):
                continue
            key = (item.get("board_index"), item.get("region_order"))
            boards.add(item.get("board_index"))
            for line in str(content).splitlines():
                line = normalise_board_line(line)
                if line:
                    seen[(item.get("board_index"), line)] += 1

    per_line: Counter = Counter()
    for (_board, line), _count in seen.items():
        per_line[line] += 1

    total = max(1, len(boards))
    return frozenset(
        line for line, count in per_line.items()
        if count >= max(2, total * min_share)
    )


@dataclass
class SectionNotes:
    """One section's notes, in the shape the exporters consume."""

    index: int
    start: float
    end: float
    title: str
    summary: str
    summariser: str
    explained: list[str] = field(default_factory=list)
    board_text: list[dict] = field(default_factory=list)
    equations: list[dict] = field(default_factory=list)
    diagrams: list[dict] = field(default_factory=list)
    key_terms: list[str] = field(default_factory=list)
    exam_hints: list[str] = field(default_factory=list)
    definitions: list[str] = field(default_factory=list)
    references: list[dict] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


# ------------------------------------------------------------------ summarisers

def summary_length(text: str, cap: int, ratio: float = 0.35) -> int:
    """How many sentences a summary of this text should be.

    A fixed cap is not a summary. With `max_summary_sentences: 6` applied to a
    seven-sentence section, TextRank returned the section - the notes read as a
    re-ordered transcript and the summariser was doing no work at all. Length
    has to scale with the source, with the configured value as a ceiling.
    """
    count = len([s for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()])
    if count <= 1:
        return 1
    return max(1, min(cap, round(count * ratio)))


def summarise_textrank(text: str, sentences: int = 3) -> str:
    """Extractive baseline: keep the most central of the lecturer's sentences.

    Cannot hallucinate, by construction - every word was said aloud. That makes
    it the control the abstractive summariser has to beat on more than fluency.
    """
    if not text.strip():
        return ""
    try:
        from sumy.nlp.tokenizers import Tokenizer
        from sumy.parsers.plaintext import PlaintextParser
        from sumy.summarizers.text_rank import TextRankSummarizer
    except ImportError:                                   # pragma: no cover
        log.warning("sumy not installed; falling back to the leading sentences")
        return " ".join(re.split(r"(?<=[.!?])\s+", text)[:sentences])

    try:
        parser = PlaintextParser.from_string(text, Tokenizer("english"))
        picked = TextRankSummarizer()(parser.document, sentences)
        summary = " ".join(str(s) for s in picked).strip()
    except Exception as exc:
        # Tokenizer data can be missing on a fresh machine; a summariser that
        # explodes should not take the whole run with it.
        log.warning("TextRank failed (%s); using the leading sentences", exc)
        summary = ""
    return summary or " ".join(re.split(r"(?<=[.!?])\s+", text)[:sentences])


_BART = None


def summarise_bart(
    text: str,
    model_name: str = "facebook/bart-large-cnn",
    device: str = "cpu",
    max_input_words: int = 700,
    min_length: int = 30,
    max_length: int = 140,
) -> str:
    """Abstractive summary. Rewrites, so it can say what was never said."""
    global _BART
    if not text.strip():
        return ""

    words = text.split()
    if len(words) < min_length:
        # Below the model's own minimum the output is padding, not a summary.
        return text.strip()
    if len(words) > max_input_words:
        text = " ".join(words[:max_input_words])

    if _BART is None:
        from transformers import pipeline

        log.info("loading summariser %s on %s", model_name, device)
        _BART = pipeline(
            "summarization", model=model_name,
            device=0 if device == "cuda" else -1,
        )
    try:
        out = _BART(text, min_length=min_length, max_length=max_length,
                    truncation=True, do_sample=False)
        return out[0]["summary_text"].strip()
    except Exception as exc:
        log.warning("BART failed (%s); falling back to TextRank", exc)
        return summarise_textrank(text)


LLM_SYSTEM = (
    "You write study notes from a university lecture. You are given what the "
    "lecturer said and, separately, what was written on the board. Write a "
    "short, factual summary of the ideas in this section.\n"
    "Rules:\n"
    "- Use only what you are given. Do not add facts, examples or formulas "
    "that are not there.\n"
    "- Prefer the board's wording for symbols, formulas and definitions: it "
    "was written deliberately, while the transcript is speech.\n"
    "- Where the transcript and the board disagree, follow the board for "
    "notation and the transcript for explanation.\n"
    "- Write plain prose in 2-5 sentences. No headings, no bullet points, no "
    "preamble such as 'In this section'.\n"
    "- Keep mathematics inline as the board writes it."
)


def llm_prompt(text: str, board: str) -> str:
    """Both modalities, labelled, so the model is told which is which.

    The point of this summariser in the comparison is that it sees the board
    as well as the speech, so the board is a separate labelled block rather
    than concatenated onto the transcript - and it is marked as OCR output,
    because it contains recognition errors the model should read past rather
    than reproduce as if they were the lecturer's words.
    """
    parts = [f"What the lecturer said:\n{text.strip()}"]
    if board.strip():
        parts.append(
            "What was written on the board (read by OCR, so it may contain "
            f"recognition errors):\n{board.strip()}"
        )
    else:
        parts.append("Nothing legible was captured from the board for this "
                     "section.")
    return "\n\n".join(parts)


def summarise_llm(text: str, board: str, config) -> str:
    """Optional third summariser; sees the board as well as the transcript.

    Returns "" when no provider is configured or the call fails, which is the
    normal case on a fresh clone - the caller then keeps whichever local
    summariser it asked for, and reports *that* one, rather than labelling a
    TextRank summary as an LLM's.
    """
    if config is None:
        # The expert is usable without a config - tests and callers that only
        # want a summary construct it that way - and "no config" plainly means
        # no LLM provider rather than a crash.
        return ""

    from lecturelens.llm_client import complete

    out = complete(llm_prompt(text, board), system=LLM_SYSTEM, config=config)
    if not out:
        return ""

    # Models like to open with "Here is a summary of..." however firmly the
    # prompt says not to. One line of cleanup is cheaper than a retry.
    return strip_preamble(out)


_PREAMBLE = re.compile(
    r"^\s*(here(?:'s| is)[^\n:]{0,60}:|summary:|in this section,?)\s*",
    re.IGNORECASE,
)


def strip_preamble(text: str) -> str:
    """Drop a leading 'Here is a summary:' and any wrapping quotes."""
    cleaned = _PREAMBLE.sub("", text.strip(), count=1).strip()
    if len(cleaned) > 1 and cleaned[0] == cleaned[-1] == '"':
        cleaned = cleaned[1:-1].strip()
    return cleaned or text.strip()


# ------------------------------------------------------------------- the expert

class NotesExpert(Expert):
    """Builds section notes from a fused section."""

    name = "notes"
    modality = "text"

    def __init__(
        self,
        summariser: str = "textrank",
        sentences: int = 3,
        device: str = "cpu",
        bart_model: str = "facebook/bart-large-cnn",
        min_board_confidence: float = 0.35,
        config=None,
        boilerplate: frozenset[str] = frozenset(),
        min_board_words: int = 2,
    ):
        self.summariser = summariser
        self.sentences = sentences
        self.device = device
        self.bart_model = bart_model
        self.min_board_confidence = min_board_confidence
        self.config = config
        #: Strings that recur across most boards - a watermark, the
        #: presenter's social handle - which are furniture rather than
        #: content and were being published as board text on every section.
        self.boilerplate = boilerplate
        self.min_board_words = min_board_words

    # -- the pieces a section is built from ---------------------------------

    def spoken_text(self, section: dict) -> str:
        """On-topic speech only.

        Phase 4 marked the sponsor read and the subscribe plea; summarising
        them as physics is exactly the failure the discourse router exists to
        prevent, so they are excluded here rather than ranked down.
        """
        return " ".join(
            s["text"] for s in section.get("sentences", [])
            if not s.get("off_topic")
        ).strip()

    def board_pieces(self, section: dict) -> tuple[list[dict], list[dict], list[dict]]:
        """Split board items into readable text, equations and figures."""
        text, equations, diagrams = [], [], []
        for item in section.get("board_items", []):
            if item.get("confidence", 0) < self.min_board_confidence \
                    and item.get("trust") == "needs_transcript":
                # Shown as uncertain rather than dropped: the reader can judge
                # a hedged line, but cannot judge one that was never offered.
                item = {**item, "uncertain": True}
            label = item.get("label")
            content = item.get("content")
            if label == "equation" and isinstance(content, str) and content.strip():
                equations.append(item)
            elif label == "diagram":
                diagrams.append(item)
            elif label in _TEXT_LABELS and isinstance(content, str) and content.strip():
                cleaned = strip_attribution(content)
                if cleaned and self.is_readable(cleaned):
                    text.append({**item, "content": cleaned})
        return text, equations, diagrams

    def is_readable(self, content: str) -> bool:
        """Is this board text worth showing a reader?

        OCR on a slide recovers fragments as well as sentences - "C", "2 2 0
        0", a stray bullet glyph - and a watermark on every frame. Published
        verbatim they fill the notes with noise that looks like content, so a
        line has to carry at least a couple of real words and not be the
        lecture's boilerplate.
        """
        normalised = normalise_board_line(content)
        if normalised in self.boilerplate:
            return False
        if is_attribution(content):
            return False
        return len(_WORDS.findall(content)) >= self.min_board_words

    def board_text_blob(self, section: dict) -> str:
        text, _, _ = self.board_pieces(section)
        return " ".join(str(i["content"]).replace("\n", " ") for i in text).strip()

    def summarise(self, text: str, board: str = "") -> tuple[str, str]:
        """-> (summary, which summariser actually produced it)."""
        wanted = summary_length(text, self.sentences)
        if self.summariser == "bart":
            return summarise_bart(text, self.bart_model, self.device), "bart"
        if self.summariser == "llm":
            out = summarise_llm(text, board, self.config)
            if out:
                return out, "llm"
            # No provider: say which summariser really ran rather than
            # labelling a TextRank summary as an LLM one.
            return summarise_textrank(text, wanted), "textrank"
        return summarise_textrank(text, wanted), "textrank"

    # -- the whole section ---------------------------------------------------

    def process(self, item) -> ExpertOutput:
        """`item` is one fused section."""
        section = item
        spoken = self.spoken_text(section)
        text_items, equations, diagrams = self.board_pieces(section)
        board_blob = " ".join(
            str(i["content"]).replace("\n", " ") for i in text_items
        ).strip()

        summary, used = self.summarise(spoken, board_blob)

        sentences = section.get("sentences", [])
        notes = SectionNotes(
            index=section["index"],
            start=float(section["start"]),
            end=float(section["end"]),
            title=section.get("title") or "",
            summary=summary,
            summariser=used,
            explained=[s["text"] for s in sentences if not s.get("off_topic")],
            board_text=text_items,
            equations=equations,
            diagrams=diagrams,
            # Exam hints are quoted, never summarised. A hint paraphrased is a
            # hint lost: "remember the sign convention" is the whole content.
            #
            # Only confident ones are surfaced. The router flags its own
            # uncertainty, and a hint it was unsure about is usually a
            # discourse transition - "now let's discuss the properties of a
            # plane mirror" was published as an exam hint at 0.31 confidence.
            # This list is a highlights feature: one wrong entry costs more
            # than a missing one, because a reader who finds junk in it stops
            # trusting the rest.
            exam_hints=[
                s["text"] for s in sentences
                if s.get("exam_hint") and not s.get("ambiguous")
            ],
            definitions=[s["text"] for s in sentences if s.get("label") == "definition"],
            references=section.get("references", []),
            meta={
                "off_topic_dropped": sum(1 for s in sentences if s.get("off_topic")),
                "board_items": len(section.get("board_items", [])),
                "spoken_words": len(spoken.split()),
            },
        )
        return ExpertOutput(
            modality="text",
            content=notes.to_dict(),
            confidence=1.0 if summary else 0.0,
            start=notes.start,
            end=notes.end,
            meta={"summariser": used, "section": notes.index},
        )
