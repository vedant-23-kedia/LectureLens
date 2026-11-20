r"""Is this recognised formula a formula, or is it noise shaped like one?

pix2tex always returns LaTeX. Given a clean equation it returns the equation;
given a smudge, a cropped axis label or a diagram it still returns LaTeX,
because that is the only thing it can return. Three real examples from one
physics lecture, all emitted into the notes as display mathematics:

    1{\cfrac{\cfrac{1}{-}}1.{\cfrac{1}{1}}
    \int{\mathbf\Phi}\ {\stackrel{\longrightarrow}{v}}{\mathit{v}}\qquad u
    \begin{array}{l}{{\mathrm{~[QCD]fiflCQtior]\cdot~}\ m\not=\frac{u}{u}}\end

Each one costs twice. In the PDF the unbalanced braces surface as a renderer
error - "Missing \begin{array}" printed where a formula should be - and the
stray `u` in the third reads as an object distance where the lecture meant the
refractive index. That is a reader being actively misled, not merely
ill-served.

The worse cost is upstream. A section whose board says "Lens Formula &
Magnification" and whose formulas are all garbage gives the summariser a
heading with nothing under it, and the model fills the gap from its own
knowledge of optics. On this lecture it filled it with $1/f = 1/v + 1/u$ - the
mirror formula, where the lens formula was wanted, and the lecturer had said
"minus" aloud thirty seconds earlier. Noise in the prompt does not merely fail
to help; it invites invention.

So this is one gate used in three places: before a formula reaches the
prompt, before it is rendered, and when the output is checked against its
source. It is deliberately a structural test rather than a semantic one -
whether the string is well-formed LaTeX with real mathematical content, not
whether the physics is right - because it has to run on every lecture,
including the ones nobody has looked at.
"""

from __future__ import annotations

import re

#: Words that legitimately appear inside `\mathrm` in a physics formula, as
#: the name of a quantity rather than a symbol. The list exists because the
#: first version of this gate treated any word in `\mathrm` as noise and so
#: threw away `shift = h(1 - 1/\mu)`, the apparent-shift formula, which is
#: both correct and one of the few the recogniser got right on this lecture.
#: An allowlist is blunter than a guess at whether a string is a real word,
#: and it is honest about its own limits: a name not on it is dropped, and the
#: fix is to add it.
MATHRM_WORDS = frozenset("""
shift app apparent real obj object img image eff net tot total max min
air glass water medium rarer denser inc incident ref refracted reflected
in out up down left right new old final initial avg mean rms crit
""".split())

#: LaTeX commands that may appear in a recognised formula. pix2tex invents
#: commands when it is guessing at pixels - `\roulos`, `\L` where `\ell` was
#: meant - and an undefined command is both a renderer error and a reliable
#: sign the rest of the string is invention too.
KNOWN_COMMANDS = frozenset("""
frac cfrac dfrac tfrac over sqrt root sum prod int oint lim limits
alpha beta gamma delta epsilon varepsilon zeta eta theta vartheta iota
kappa lambda mu nu xi pi rho sigma tau upsilon phi varphi chi psi omega
Gamma Delta Theta Lambda Xi Pi Sigma Upsilon Phi Psi Omega
partial nabla infty propto approx sim simeq cong equiv neq leq geq ll gg
times cdot cdots ldots div pm mp ast star circ bullet degree prime
sin cos tan cot sec csc arcsin arccos arctan sinh cosh tanh log ln exp
mathrm mathbf mathit mathcal mathbb mathsf mathtt boldsymbol text textrm
displaystyle textstyle scriptstyle scriptscriptstyle
left right big Big bigg Bigg bigl bigr Bigl Bigr biggl biggr Biggl Biggr
begin end array matrix pmatrix bmatrix cases aligned align
quad qquad hspace vspace space thinspace
hat bar vec dot ddot tilde widehat widetilde overline underline
stackrel overset underset substack
longrightarrow rightarrow leftarrow Rightarrow Leftarrow to mapsto
not nots colon semicolon label ell Re Im forall exists
perp parallel angle triangle square diamond perp
leftrightarrow Leftrightarrow uparrow downarrow implies iff
subset supset subseteq supseteq in notin cup cap emptyset
max min sup inf det gcd deg bmod pmod
operatorname mbox textbf textit textsf texttt rm bf it
nonumber notag phantom hphantom vphantom mathop limsup liminf
""".split())
# The last three lines were added after the study document was built. The
# list was assembled from what pix2tex emits, and a model writing prose
# reaches for a wider vocabulary: `\perp` and `\parallel` in the transverse
# and lateral magnification formulas were reported as commands that do not
# exist, in formulas that render perfectly.

_COMMAND = re.compile(r"\\([A-Za-z]+)")
_MATHRM = re.compile(r"\\(?:mathrm|text|textrm|mathit|mathbf)\s*\{([^{}]*)\}")

#: Sequences pix2tex produces from non-mathematical pixels. Each was taken
#: from real output, not imagined: the bracketed fragments of a cropped
#: caption, repeated \cfrac from a smudge, a fraction of a symbol over itself.
NOISE_PATTERNS = (
    re.compile(r"\[[A-Za-z]{3,}\]"),                     # [QCD], [fifl...]
    re.compile(r"(\\cfrac\s*\{\s*){2,}"),                # nested empty cfrac
    # A symbol divided by itself. `\frac{u}{u}` and `\frac{\beta}{\beta}` are
    # not formulas anyone writes; they are what the recogniser returns when it
    # sees the same shape twice.
    re.compile(r"\\[cd]?frac\s*\{\s*(\\?\w+)\s*\}\s*\{\s*\1\s*\}"),
    re.compile(r"[A-Za-z]{8,}"),                         # a run of letters
)


def unknown_commands(latex: str) -> list[str]:
    r"""Commands in this string that are not real LaTeX.

    `\roulos` is not a command; it is the recogniser filling space. One of
    these is enough to distrust the whole expression.
    """
    return sorted({name for name in _COMMAND.findall(latex or "")
                   if name not in KNOWN_COMMANDS})


def garbled_words(latex: str) -> list[str]:
    r"""Words inside `\mathrm{...}` that are not quantity names.

    `\mathrm{shift}` names a quantity. `\mathrm{infecer\,Meqrlicetior}` is
    "Linear Magnification" after a bad reading, and a formula whose operands
    are misread words has nothing recoverable in it.
    """
    bad = []
    for body in _MATHRM.findall(latex or ""):
        # Commands nested inside are handled by unknown_commands; scanning
        # their names here would report `\cdot` as a garbled word.
        body = _COMMAND.sub(" ", body)
        for word in re.findall(r"[A-Za-z]+", body):
            if len(word) >= 4 and word.lower() not in MATHRM_WORDS:
                bad.append(word)
    return bad


def salvage_formula(latex: str) -> str:
    r"""The readable part of a formula the recogniser padded with noise.

    pix2tex is given a crop, not a formula, so when a board shows one equation
    with a sketch beside it the output is the equation followed by whatever
    the sketch became:

        {\mathrm{shift}}=h\left(1-\frac{1}{\mu}\right)\qquad\sim\gamma\Biggl...

    The apparent-shift formula is correct and complete up to the `\qquad`.
    Rejecting the whole string loses a formula the lecture actually taught, so
    the string is split on the spacing commands that separate independent
    expressions and each piece is put through the gate on its own.

    Returns "" when nothing survives, so the caller can treat it as a reject.
    """
    text = (latex or "").strip()
    if is_readable_formula(text):
        return text
    pieces = re.split(r"\\qquad|\\quad|\\;|\\,(?=\s*\\)", text)
    kept = [p.strip() for p in pieces if is_readable_formula(p.strip())]
    return kept[0] if len(kept) == 1 else r" \qquad ".join(kept)

#: Commands that carry meaning rather than decoration. A formula with none of
#: these and no operator is usually a label the recogniser was handed.
MATH_COMMANDS = (
    "frac", "cfrac", "dfrac", "sqrt", "sum", "int", "prod", "lim", "partial",
    "mu", "lambda", "theta", "alpha", "beta", "pi", "Delta", "nabla", "infty",
    "times", "cdot", "div", "pm", "mp", "leq", "geq", "neq", "approx",
)

#: What makes a string a statement rather than a name. Subscripts and
#: superscripts are deliberately absent: `F_{1}` and `R_{2}` are labels off a
#: ray diagram, perfectly good LaTeX and not formulas, and admitting `_` here
#: let every axis label through the gate.
OPERATORS = set("=+-/<>")


def braces_balanced(latex: str) -> bool:
    r"""Do `{`, `}` and `\begin`/`\end` pair up?

    An unbalanced formula is not a formula a renderer can set, and it is the
    single most common shape of pix2tex noise: the recogniser stops mid-token
    when it runs out of plausible pixels.
    """
    depth = 0
    for char in latex:
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth < 0:
                return False
    if depth != 0:
        return False
    return len(re.findall(r"\\begin\{", latex)) == len(
        re.findall(r"\\end\{", latex))


def looks_like_noise(latex: str) -> bool:
    return any(pattern.search(latex) for pattern in NOISE_PATTERNS)


def has_mathematical_content(latex: str) -> bool:
    """Is there an operator or a real mathematical command in here?

    `(a)` and `F_{1}` are legitimate LaTeX and legitimate labels; neither is
    a formula worth setting on its own line.
    """
    if any(char in OPERATORS for char in latex):
        return True
    return any(f"\\{name}" in latex for name in MATH_COMMANDS)


def is_readable_formula(latex: str, min_length: int = 3,
                        max_length: int = 400) -> bool:
    """The gate. True when this is worth showing a reader or a model.

    It errs towards rejection. A formula wrongly dropped is one the reader can
    still see in the board crop beside it, and that the transcript still
    describes in words; a formula wrongly kept is either a renderer error on
    the page or a prompt that invites the model to invent one.
    """
    text = (latex or "").strip()
    if not (min_length <= len(text) <= max_length):
        return False
    if not braces_balanced(text):
        return False
    if looks_like_noise(text):
        return False
    if unknown_commands(text):
        return False
    if garbled_words(text):
        return False
    return has_mathematical_content(text)


def readable_formulas(items, key: str = "content") -> list:
    """Keep the items whose formula survives the gate, salvaged where it can be.

    An item that needed salvaging comes back with the trimmed formula under
    `key` and the original under `key + "_raw"`, so nothing is lost silently
    and the cache still records what the recogniser actually returned.
    """
    kept = []
    for item in items or []:
        if not isinstance(item, dict):
            if is_readable_formula(str(item or "")):
                kept.append(item)
            continue
        original = str(item.get(key) or "")
        salvaged = salvage_formula(original)
        if not salvaged:
            continue
        if salvaged != original.strip():
            item = dict(item)
            item[key] = salvaged
            item[f"{key}_raw"] = original
            item["salvaged"] = True
        kept.append(item)
    return kept


# ------------------------------------------------------------ groundedness

#: Commands that change how a formula is set without changing what it says.
#: These are removed by name while the backslashes are still there, because
#: stripping backslashes first turns `\bigl` into the text `bigl` and leaves
#: it sitting inside the canonical form - which is what made the groundedness
#: check report `1/f=g-1bigl1/r_1-1/r_2bigr` as unsupported for a formula the
#: lecturer had stated aloud.
_DECORATION = re.compile(
    r"\\(?:displaystyle|textstyle|scriptstyle|scriptscriptstyle"
    r"|left|right|bigl|bigr|Bigl|Bigr|biggl|biggr|Biggl|Biggr"
    r"|big|Big|bigg|Bigg|mathrm|mathbf|mathit|mathcal|mathbb|mathsf|mathtt"
    r"|boldsymbol|text|textrm|mbox|operatorname|limits|nolimits"
    r"|perp|parallel|circ|degree|thinspace|space|quad|qquad|hspace|vspace"
    r"|!|,|;|:|\s)")

#: What is left after decoration: braces, dollars, stray backslashes and
#: whitespace, none of which carry meaning once the structure is resolved.
_STRIP = re.compile(r"[\s{}$\\]")


def _balanced_group(text: str, start: int) -> tuple[str, int]:
    """The `{...}` beginning at `start`, and the index just past it."""
    depth = 0
    for index in range(start, len(text)):
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1:index], index + 1
    return text[start + 1:], len(text)


def resolve_fractions(text: str) -> str:
    r"""`\frac{\mu_{2}}{v}` -> `(\mu_{2})/(v)`, nesting and all.

    A regular expression cannot do this: `\frac{...}{...}` whose arguments
    themselves contain braces needs brace matching, and the first version of
    this used a regex and left `frac` sitting in the output. That residue is
    what made the groundedness check fire on eleven sections out of twelve -
    `fracg_2v` matches nothing, so every real formula looked unattested.
    """
    for _ in range(6):                       # nesting depth, generously
        match = re.search(r"\\[cdt]?frac\s*(?=\{)", text)
        if not match:
            break
        numerator, after = _balanced_group(text, match.end())
        while after < len(text) and text[after] in " \t":
            after += 1
        if after >= len(text) or text[after] != "{":
            break
        denominator, end = _balanced_group(text, after)
        text = (text[:match.start()] + f"({numerator})/({denominator})"
                + text[end:])
    return text


#: Operands that are words rather than symbols. `\text{image distance} =
#: \text{object distance}` is a sentence set as mathematics, not a formula,
#: and comparing it against a transcript is meaningless: it was flagged as
#: unattested in four sections where the lecturer had said it in so many words.
_WORD_OPERAND = re.compile(r"\\(?:text|mathrm|textrm|mbox)\s*\{[^{}]*[A-Za-z]{3,}")


def canonical_relation(latex: str) -> str:
    r"""`\frac{1}{f}=\frac{1}{v}+\frac{1}{u}` -> `1/f=1/v+1/u`.

    Signs survive on purpose. The whole point is to tell $1/v-1/u$ from
    $1/v+1/u$, which are the lens and mirror formulas and not interchangeable.
    """
    text = resolve_fractions(latex or "")
    text = re.sub(r"\\(?:mu|lambda|theta|alpha|beta|pi|rho|sigma|phi)", "G",
                  text)
    # Decoration by name first, while the backslashes still mark where the
    # commands begin and end.
    text = _DECORATION.sub("", text)
    text = _STRIP.sub("", text)
    return text.replace("(", "").replace(")", "").lower()


def spoken_relations(text: str) -> str:
    """The source text with spoken mathematics turned back into operators.

    Speech spells mathematics out - "1 by f is equal to 1 by v minus 1 by u" -
    so the words have to become operators before any comparison can be made.
    This is the cheap half of groundedness and it is the half that matters: a
    lecturer states the formulas that count out loud.
    """
    lowered = f" {(text or '').lower()} "
    # Numbers first, and as whole words. A lecturer says "f is equal to R by
    # two", which canonicalised to `f=r/two` and so never matched the board's
    # `f=R/2` - a formula stated aloud, written down, and flagged as
    # unsupported by both.
    # On word boundaries, not space-padded: the transcript ends the sentence
    # "f is equal to R by two." with a full stop, so a `" two "` replacement
    # never fired and `f=r/two` never matched the board's `f=R/2`.
    for word, digit in (("zero", "0"), ("one", "1"), ("two", "2"),
                        ("three", "3"), ("four", "4"), ("five", "5"),
                        ("six", "6"), ("seven", "7"), ("eight", "8"),
                        ("nine", "9"), ("ten", "10"),
                        ("half", "1/2"), ("twice", "2*")):
        lowered = re.sub(rf"\b{word}\b", digit, lowered)
    for word, symbol in (
        (" is equal to ", "="), (" equals ", "="), (" equal to ", "="),
        (" is given by ", "="), (" is ", "="),
        (" divided by ", "/"), (" by ", "/"), (" over ", "/"),
        (" upon ", "/"), (" minus ", "-"), (" plus ", "+"),
        (" into ", "*"), (" times ", "*"),
        (" squared ", "^2"), (" square ", "^2"),
    ):
        lowered = lowered.replace(word, symbol)
    return re.sub(r"[^a-z0-9=+\-*/^.]", "", lowered)


def relations_in(latex_or_text: str) -> list[str]:
    """Every `a = b` relation inside `$...$`, `$$...$$` or `\\[...\\]`.

    A chain `a = b = c` becomes the pairs `a=b` and `b=c`, because that is
    how the source states it: a lecturer says "sin i over sin r is mu, which
    is c1 over c2", and matching the whole chain against speech never
    succeeds while matching each link often does.

    Relations whose operands are words rather than symbols are left out: see
    `_WORD_OPERAND`.
    """
    found = []
    for match in re.finditer(r"\$\$(.+?)\$\$|\\\[(.+?)\\\]|\$(.+?)\$",
                             latex_or_text or "", flags=re.S):
        body = next((g for g in match.groups() if g), "")
        for piece in re.split(r",|\\qquad|\\quad|;", body):
            if "=" not in piece or _WORD_OPERAND.search(piece):
                continue
            sides = [canonical_relation(side)
                     for side in re.split(r"=+", piece) if side.strip()]
            sides = [s for s in sides if s]
            for left, right in zip(sides, sides[1:]):
                relation = f"{left}={right}"
                if len(relation) > 3:
                    found.append(relation)
    return found


def unattested_relations(summary: str, source: str) -> list[str]:
    """Relations the summary states that its source never does.

    Returns the canonical forms, because that is what a warning should name:
    whoever reads the log needs to see `1/f=1/v+1/u` and recognise it, not be
    told that "a formula" was unsupported.

    **Low precision, and measured.** On the physics lecture this was written
    for it flags 7 sections of 12, and most of those flags are wrong: the
    lecturer does state the formula, in words that do not canonicalise to the
    same string. "mu 1 upon mu 2" against `\\mu_{1}/\\mu_{2}` matches; "sin i
    over sin r" against `\\frac{\\sin i}{\\sin r}` does not, because speech
    names symbols rather than spelling them. Matching symbolic mathematics
    against spontaneous speech is a harder problem than it appears, and this
    does not solve it.

    So it is a diagnostic to read by hand, never a gate and never a defect
    list shown to a reader - a low-precision flag dressed up as a finding gets
    ignored, and takes the true findings with it.

    What actually prevented the fabricated formula was upstream: keeping
    unreadable OCR out of the prompt, so the model is never handed a board
    heading with nothing under it. This is the check that would have caught it
    afterwards, kept because knowing a formula is unsupported is worth
    something even at this hit rate, and because the measurement above is
    worth recording.
    """
    haystack = spoken_relations(source) + "||" + canonical_relation(source)
    return [relation for relation in relations_in(summary)
            if relation not in haystack]
