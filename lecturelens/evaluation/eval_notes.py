r"""Score a lecture's notes against the faults a human review found in them.

A review of the Ray Optics notes scored them 6.5/10 and named six faults.
Fixing six faults in one lecture is worth little on its own: the same faults
appear wherever the same conditions do, and nobody is going to read thirty-five
sections of every future lecture looking for them. So each finding is turned
into something countable, and the count runs on every lecture.

The findings, and what each became:

=========================================  ====================================
"broken math code (Missing \begin{array})"  `broken_formulas`
"garbled OCR text under images"             `junk_captions`
"several diagrams repeat across pages"      `repeated_figures`
"random keyword dumps"                      `phantom_key_terms`
"awkward filler lines ('over here' refers   `meta_references`,
 to the printed above)"                      `repeated_reference_lines`
"writes the lens formula with a plus sign"  `ungrounded_numbers` (partly: see
                                             below)
=========================================  ====================================

Every count has zero as its target, and every one of them is a thing a
program can see. That is the whole design constraint: a metric a human has to
adjudicate is a metric that stops being computed by the third lecture.

What is deliberately **not** here is a score. The review's own 6.5/10 was
useful because a person wrote it after reading the notes, and a weighted sum
of these counts would look like the same judgement while measuring something
much narrower. These are the faults that were found and can be counted, not a
definition of what good notes are.

The sign error has no honest check behind it. Telling a lens formula from a
mirror formula means knowing which one the lecture was about, and the attempt
at that (`latex_quality.unattested_relations`) flags 7 sections in 12 with
most of those wrong. The defence against it is upstream - keeping unreadable
OCR out of the prompt, so the model is never handed a heading with nothing
under it - and upstream defences are tested, not measured here.
"""

from __future__ import annotations

import collections
import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

from lecturelens.experts.notes import ungrounded_numbers
from lecturelens.latex_quality import braces_balanced, unknown_commands
from lecturelens.nlp.keywords import is_contiguous_phrase
from lecturelens.vision.figures import is_caption_worthy

log = logging.getLogger(__name__)

#: Phrases that mention the recording rather than the subject. The notes were
#: asked to read as a student's write-up, and "the printed above" is not
#: something a person writes. Matched on the rendered Markdown, because that
#: is what a reader sees.
META_PHRASES = (
    "the lecturer", "the speaker", "the video", "this video", "the recording",
    "on the board", "the board shows", "the board lists", "the board gives",
    "described on the board", "the slide shows", "the slide above",
    "in this section", "as shown above", "the printed above", "over here",
    "refers to the printed", "as we can see", "in the figure above",
)

#: Blocks where a mention of the recording is correct and must not be counted.
#: Exam hints are quoted verbatim by design - "make sure you see this video
#: again before the exam" is the hint, and paraphrasing it loses it - and the
#: collapsed transcript is a verbatim record by definition. Counting either
#: reported two faults on a lecture that had none.
#: Both exam-hint blocks are matched: the per-section one and the
#: document-level "at a glance" roll-up, which repeats every hint near the
#: top. Covering only the first still reported "this video" as a fault on a
#: lecture whose only mention of it was a hint quoted twice on purpose.
_VERBATIM_BLOCKS = (
    re.compile(r"<details>.*?</details>", re.S),
    re.compile(r"^#{2,3} Exam hints[^\n]*$.*?(?=^#{2,3} |\Z)", re.M | re.S),
)

_IMAGE = re.compile(r"!\[(?P<caption>.*?)\]\((?P<path>.*?)\)")
_DISPLAY_MATH = re.compile(r"^\$\$\s*$(?P<body>.*?)^\$\$\s*$",
                           re.M | re.S)
_KEY_TERMS = re.compile(r"^\*\*Key terms:\*\*(?P<rest>.*)$", re.M)
_BACKTICKED = re.compile(r"`([^`]+)`")
_REFERENCE_LINE = re.compile(r'^_".*?" .*?refers? to the .*?\._$', re.M)


@dataclass
class NotesQuality:
    """Counts of the faults a review of real notes turned up. Zero is good."""

    video_id: str
    sections: int = 0
    #: Which summariser produced these notes. In the table because it
    #: explains the outliers: TextRank picks existing sentences and so cannot
    #: follow a prompt rule about mentioning the recording, and a lecture
    #: summarised by it will always carry faults an LLM-written one does not.
    summariser: str = "?"

    broken_formulas: int = 0
    repeated_figures: int = 0
    junk_captions: int = 0
    phantom_key_terms: int = 0
    key_terms: int = 0
    meta_references: int = 0
    repeated_reference_lines: int = 0
    ungrounded_numbers: int = 0
    unreadable_board_lines: int = 0
    detail: dict = field(default_factory=dict)

    @property
    def faults(self) -> int:
        return (self.broken_formulas + self.repeated_figures
                + self.junk_captions + self.phantom_key_terms
                + self.meta_references + self.repeated_reference_lines
                + self.ungrounded_numbers)

    def to_dict(self) -> dict:
        data = {k: v for k, v in vars(self).items() if k != "detail"}
        data["faults"] = self.faults
        data["detail"] = self.detail
        return data


def count_broken_formulas(markdown: str) -> tuple[int, list[str]]:
    r"""Display formulas that will not render.

    These are what printed "Missing \begin{array}" in the PDF where an
    equation should have been: pix2tex output with unbalanced braces, set as
    mathematics because it arrived in the equations list.

    The test is renderability alone - balanced braces and real commands -
    and deliberately not `is_readable_formula`, which this used at first.
    That gate asks a different question: whether OCR output can be trusted.
    It rejects any word inside `\text{}` that is not a known quantity name,
    which is right for pix2tex and wrong here, because the study document's
    formulas are written in prose by a model that spells. It counted
    `m = -\frac{v}{u} = \frac{\text{height of image}}{\text{height of
    object}}` as a formula that will not render, and that formula renders.

    Trustworthiness is still gated, at the point where OCR output is
    admitted - see `lecturelens.experts.notes.board_pieces`.
    """
    broken = []
    for match in _DISPLAY_MATH.finditer(markdown):
        body = match.group("body").strip()
        if not body:
            continue
        if not braces_balanced(body) or unknown_commands(body):
            broken.append(body)
    return len(broken), broken[:5]


def count_repeated_figures(markdown: str) -> tuple[int, list[str]]:
    """Figures printed more than once in the document.

    Boards outnumber sections about five to one and most boards belong to two
    sections, so without a document-wide record the same crop lands on two
    pages. Ten of twenty-three figures were duplicated before this was
    counted.
    """
    paths = [m.group("path") for m in _IMAGE.finditer(markdown)]
    counts = collections.Counter(paths)
    extra = sum(n - 1 for n in counts.values() if n > 1)
    return extra, [Path(p).name for p, n in counts.items() if n > 1][:5]


def count_junk_captions(markdown: str) -> tuple[int, list[str]]:
    """Captions made of OCR scraps rather than words.

    `*>*` and `*F1}, (a), (b)*` under real diagrams: worse than no caption,
    because they look like content and carry none.
    """
    junk = []
    for match in _IMAGE.finditer(markdown):
        caption = match.group("caption").strip()
        if not caption:
            junk.append("(empty)")
            continue
        parts = [p.strip() for p in caption.split(",") if p.strip()]
        if parts and not any(is_caption_worthy(p) for p in parts):
            junk.append(caption)
    return len(junk), junk[:5]


def count_phantom_key_terms(markdown: str, source: str
                            ) -> tuple[int, int, list[str]]:
    """Key terms that do not occur in the lecture as a phrase.

    KeyBERT's vectoriser removes stopwords before forming n-grams, so
    "refracting surfaces and mu is the relative refractive index" yields the
    bigram `surfaces mu`. It was never said, never written, and means nothing.

    -> (phantom count, total count, examples)
    """
    terms = []
    for match in _KEY_TERMS.finditer(markdown):
        terms += _BACKTICKED.findall(match.group("rest"))
    phantom = [t for t in terms if not is_contiguous_phrase(t, source)]
    return len(phantom), len(terms), phantom[:8]


def count_meta_references(markdown: str) -> tuple[int, list[str]]:
    """Mentions of the recording instead of the subject.

    The notes were asked to read as a student's own write-up. Counted on the
    rendered Markdown and outside the blocks that are quoted verbatim on
    purpose - the collapsed transcript and the exam hints, where "see this
    video again before the exam" is the content and a paraphrase of it is
    nothing. See `_VERBATIM_BLOCKS`.
    """
    body = markdown
    for block in _VERBATIM_BLOCKS:
        body = block.sub("", body)
    body = re.sub(_REFERENCE_LINE, "", body)
    lowered = body.lower()
    found = [phrase for phrase in META_PHRASES if phrase in lowered]
    return sum(lowered.count(phrase) for phrase in found), found[:6]


def count_repeated_reference_lines(markdown: str) -> tuple[int, list[str]]:
    """Cross-modal reference lines beyond a couple per section.

    Resolving "over here" to the thing on screen is useful once. Four
    consecutive lines of it read as a machine fault, which is how it was
    reported.
    """
    per_section = [0]
    for line in markdown.splitlines():
        if line.startswith("## "):
            per_section.append(0)
        elif _REFERENCE_LINE.match(line.strip()):
            per_section[-1] += 1
    excess = sum(max(0, n - 2) for n in per_section)
    return excess, [f"{n} lines in one section"
                    for n in per_section if n > 2][:3]


def evaluate_notes(notes_path, markdown_path=None) -> NotesQuality:
    """Count every fault the review found, on one lecture's notes."""
    notes_path = Path(notes_path)
    notes = json.loads(notes_path.read_text(encoding="utf-8"))
    markdown_path = Path(markdown_path or notes_path.with_suffix(".md"))
    markdown = (markdown_path.read_text(encoding="utf-8")
                if markdown_path.exists() else "")

    sections = notes.get("sections", [])
    # The lecture itself, as the notes were allowed to see it: what was said
    # plus what was read off the board. A key term has to occur in here.
    source = " ".join(
        " ".join(s.get("explained") or [])
        + " " + " ".join(str(i.get("content") or "")
                         for i in (s.get("board_text") or []))
        for s in sections
    )

    quality = NotesQuality(
        video_id=notes_path.parent.name,
        sections=len(sections),
        summariser=notes.get("stats", {}).get("requested_summariser")
        or (sections[0].get("summariser") if sections else "?") or "?",
    )
    quality.broken_formulas, broken = count_broken_formulas(markdown)
    quality.repeated_figures, repeats = count_repeated_figures(markdown)
    quality.junk_captions, junk = count_junk_captions(markdown)
    (quality.phantom_key_terms, quality.key_terms,
     phantoms) = count_phantom_key_terms(markdown, source)
    quality.meta_references, metas = count_meta_references(markdown)
    quality.repeated_reference_lines, refs = count_repeated_reference_lines(
        markdown)
    # Recomputed rather than read from the cache. The cache holds what the
    # model produced; the checks live here, so improving a check must not
    # require re-running the model. The first version trusted the cached
    # field and went on reporting `1, 2, 3` from a lecture after the
    # false positive had been fixed.
    ungrounded = [
        number
        for s in sections
        for number in ungrounded_numbers(
            s.get("summary") or "",
            " ".join(s.get("explained") or [])
            + " " + " ".join(str(i.get("content") or "")
                             for i in (s.get("board_text") or [])))
    ]
    quality.ungrounded_numbers = len(ungrounded)
    quality.unreadable_board_lines = sum(
        1 for s in sections for i in (s.get("board_text") or [])
        if i.get("uncertain"))
    quality.detail = {
        "broken_formulas": broken,
        "repeated_figures": repeats,
        "junk_captions": junk,
        "phantom_key_terms": phantoms,
        "meta_references": metas,
        "repeated_reference_lines": refs,
        "ungrounded_numbers": ungrounded[:8],
    }
    return quality


FIELDS = (
    ("broken_formulas", "formulas that will not render"),
    ("repeated_figures", "figures printed twice"),
    ("junk_captions", "captions of OCR scraps"),
    ("phantom_key_terms", "key terms never said"),
    ("meta_references", "mentions of the recording"),
    ("repeated_reference_lines", "excess cross-reference lines"),
    ("ungrounded_numbers", "numbers not in the lecture"),
)


def report(results: list[NotesQuality],
           title: str = "NOTES QUALITY") -> str:
    """The table, with the review that produced it named in it."""
    lines = [title, "=" * len(title), "",
             "Each column is a fault a human review of the Ray Optics notes "
             "found by reading",
             "them. Zero is the target. These are the faults that were found "
             "and can be",
             "counted - not a definition of good notes, and not a score.", ""]
    if not results:
        return "\n".join(lines + ["no notes to score"])

    header = f"{'lecture':16}{'secs':>5}{'by':>12}"
    for key, _ in FIELDS:
        header += f"{key.split('_')[0][:7]:>9}"
    lines += [header + f"{'faults':>8}"]
    for quality in results:
        row = (f"{quality.video_id:16}{quality.sections:>5}"
               f"{quality.summariser[:11]:>12}")
        for key, _ in FIELDS:
            row += f"{getattr(quality, key):>9}"
        lines.append(row + f"{quality.faults:>8}")

    lines += ["", "columns:"]
    for key, meaning in FIELDS:
        lines.append(f"  {key.split('_')[0][:7]:9} {meaning}")

    worst = [q for q in results if q.faults]
    if worst:
        lines += ["", "what is left, by lecture:"]
        for quality in worst:
            for key, meaning in FIELDS:
                examples = quality.detail.get(key) or []
                if getattr(quality, key) and examples:
                    shown = ", ".join(str(e)[:40] for e in examples[:3])
                    lines.append(f"  {quality.video_id}: {meaning} - {shown}")
    else:
        lines += ["", "No faults found in any lecture."]
    return "\n".join(lines)
