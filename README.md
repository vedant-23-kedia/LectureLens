# LectureLens

A multi-expert, multimodal NLP system that turns a lecture video into structured
study notes and timestamped chapters — using both what the lecturer **says**
and what they **write on the board**.

Most lecture summarisers listen only to the audio, and lose every equation,
diagram and worked derivation. LectureLens reads the board as a second modality
and fuses the two.

## Results at a glance

Every number below is reproduced by `python scripts/reproduce_all.py`, which
runs all ten measurements in about six minutes and writes the full tables to
`evaluation/results/`.

Two kinds of number live in there and they reproduce differently.

**Fixed**: the OCR rates, the notes-quality counts, and the discourse router,
which is TF-IDF and hand-written rules and gives the same digits every time.

**Not fixed**: anything that trains or generates. The board router fine-tunes
MobileNetV3 on each run and landed on 72.3% once and 73.2% the next, ±2.1
across folds either way. The summariser has a temperature, so ROUGE-1 on the
reference lecture moved from 28.4% to 27.5% purely because the notes were
regenerated. In both cases the comparison holds where the digit does not: the
router still beats CLIP's 70.3% and is still three times steadier, and the
summary still sits far above its controls (27.5% against 17.8% and 13.2%).
Read those rows as a gap rather than as a value, and expect your own run to
differ in the last digit.

| What was measured | Result | Against |
| --- | --- | --- |
| Board router (242 crops, 5-fold CV) | **73.2%** accuracy | CLIP zero-shot 70.3%, and far steadier: ±2.1 across folds against ±5.0 |
| Discourse router (409 sentences, 5-fold CV) | **56.5%** macro F1 | TF-IDF+LogReg 39.9%, fine-tuned DistilBERT 22.1% |
| OCR, routed stack | **12.4-52.6%** CER across 4 lectures | A 2B vision-LLM on the physics lecture: 50.3% mean, 17.3% median |
| Does the board earn its place? | **+3.5** ROUGE-1 (BART) | The same summariser denied the board |
| Notes quality, 7 fault classes | **0 faults** on all four lectures | A human review that found six |
| Study document length | **61-80% shorter** | The full timestamped record |

Three of those deserve a second look rather than a nod:

- **DistilBERT loses badly** to a rule-and-TF-IDF hybrid, because five
  examples of `exam_hint` is not a training set. Scale is not always the
  answer and this says so.
- **The vision-LLM wins on the median and loses on the mean.** On a typical
  board the two are level; the specialist stack's advantage is that it has
  no catastrophic readings and the general model has three kinds.
- **An extractive baseline beats the LLM** on every ROUGE column. Partly an
  artefact of how ROUGE works, and exactly why the baseline is kept.

The honest gaps - 13 transcribed board frames against the brief's ~30, and
one lecture of reference notes against 10-15 - are set out in **What Phase 8
does not cover** near the end, along with what they do and do not support.

## How it works

```
Lecture video
  |-- Speech expert (faster-whisper) -> cleaning -> topic segmentation
  |        `-- Transcript router: definition / example / derivation / exam hint / off-topic
  |
  `-- Keyframe extraction (OpenCV + SSIM) -> board preprocessing
           `-- Board router -> printed (PaddleOCR) | handwriting (TrOCR)
                             | equation (pix2tex)  | diagram (crop + caption)
                 `-- OCR correction: transcript-guided vocabulary + fuzzy matching
                            |
  Fusion: timestamp alignment, cross-modal reference resolution,
          confidence-weighted merging
                            |
  Notes expert  ->  notes.md, notes.pdf, notes_full.md, notes_full.pdf
```

The two **routers** are the heart of the system: they are gating networks we
train and measure ourselves, not LLM prompts. The board router starts zero-shot
(CLIP) and is replaced by a fine-tuned MobileNetV3; the transcript router starts
as TF-IDF + logistic regression and is replaced by a fine-tuned DistilBERT.
Every stage — segmentation, OCR correction, discourse classification,
summarisation — is a real NLP component with its own evaluation.

## Honest timestamps

Everything downstream — chapter links, attaching board images to the right
section, resolving "this formula" to what was on screen — depends on sentence
times being real. Auto-generated captions give none: they arrive as
unpunctuated chunks (`"and today we are going to revise the"`) with timings only
per chunk.

So the audio branch works on a **word-level timeline**. Caption chunks have
their duration divided across words in proportion to character length; Whisper
supplies exact per-word times. Filler removal, punctuation restoration and
sentence splitting then all operate over those words, and a sentence's start and
end are read back off the words that actually survived into it — never
interpolated. Words carry an `exact` flag so later phases can tell measured
timings from estimated ones.

For caption input, punctuation restoration is not a polish step — it is the
**only** sentence signal that exists. YouTube's auto-captions are contiguous to
the millisecond (measured on the reference lecture: 488 inter-cue gaps, every
one exactly 0.00s), so there is no silence to split on. We therefore run the
punctuation model ourselves over our own word list and read one label back per
word, which keeps the timeline intact by construction rather than by re-aligning
rewritten text. If the model is unavailable the fallback splits on pauses, and
when there are no pauses either it says so loudly instead of emitting
fixed-length blocks that would look like real structure.

Whisper punctuates its own output, so restoration is skipped when the source
text already carries sentence punctuation — detected from the rate of terminal
marks, not assumed from the route.

## Measured, not eyeballed

Many lecture videos ship with creator-authored YouTube chapters. Those are
human-labelled topic boundaries, so segmentation can be **scored** rather than
judged by eye — see
[evaluation/eval_segmentation.py](lecturelens/evaluation/eval_segmentation.py),
which reports boundary precision/recall/F1 at a time tolerance plus WindowDiff.
Every run on a video with chapters prints the comparison automatically.

On the reference lecture (13 chapters): **P=100% R=92% F1=96%**, mean offset
10.3s. Tuning `depth_threshold` against this ground truth rather than by eye
moved F1 from 67% to 96%.

ASR domain errors are handled the same way — with evidence rather than guesswork.
A general speech model mishears subject terms it has no reason to expect
("Ray Optics" → "Reoptics", "JEE NEET" → "J, Neat", "boards" → "Boats").
The fix is not clearer or slower audio; it is vocabulary. The video's own title,
tags and chapter headings become Whisper's `initial_prompt`
([nlp/domain_vocab.py](lecturelens/nlp/domain_vocab.py)), which corrected all
three terms at identical decode cost.

## Reading the board

A lecture video is mostly redundant: nothing changes for thirty seconds but the
lecturer's arm, then the board is wiped and refilled. The video branch keeps one
image per *board state*, taken when that state is most complete.

Three decisions carry most of the quality, and each was wrong at first and fixed
against the synthetic lecture in [tests/synthetic_video.py](tests/synthetic_video.py),
whose change moments are known exactly:

- **The threshold is adaptive.** A board change is an outlier in *this* video's
  own SSIM-drop distribution (`mean + 2σ`), not a fixed cutoff. Measured, a real
  wipe scores ≈0.07 while the config's nominal `ssim_threshold: 0.85` demands
  0.15 — so a fixed threshold detected nothing at all. A test pins this: fixed
  finds 0 of 3 changes, adaptive finds 3 of 3.
- **The frame saved is the one *before* the change.** A lecturer writes
  progressively and then erases, so the moment before a wipe holds the fullest
  board and the moment after is blank. A test asserts the saved frames carry
  more writing than any post-wipe frame.
- **Lecturer removal only touches the lecturer.** A short temporal median at
  sampling time removes a *moving* lecturer outright. Any residue is masked by
  differencing against nearby frames **from the same board state** — sampling
  forward in time crosses the wipe and erases the newest writing — and a
  component counts as a person only if it is large, solid *and* at least as
  tall as it is wide. That last test is what stops a line of writing, merged
  into a solid bar by morphology, from being erased as a person.

SSIM is the right metric here, which was worth checking rather than assuming: an
ink-difference measure separated changes from non-changes by only 1.13× against
SSIM's 1.85×, because writing accumulating within a state changes ink as much as
a wipe does.

**Sampling goes through ffmpeg, not per-sample seeking.** Measured on the
reference lecture, an OpenCV random seek costs ~1058 ms against ~9 ms for a
sequential frame, because each seek re-decodes from the preceding keyframe.
Scoring took 24 minutes that way and 37 seconds through one ffmpeg pass, which
emits only the sampled frames, already greyscaled and downscaled. The frame
groups must be *centred* on their sample time: running them forward instead lets
a group straddle a wipe, mixing two board states and splitting one change across
two samples (measured: 2 of 3 changes found instead of 3 of 3).

Known limits, both visible on the reference lecture:

- **A lecturer who never moves cannot be recovered.** On this lecture the
  presenter stands on the left throughout, and was detected in the background
  median itself at 17.5% — the board behind him was never observed by any
  frame. Differencing cannot see him at all, which is what
  `board_preprocess.person_model_path` (MediaPipe) is for. Rather than inpaint
  and invent board content, the region is flattened to the board's own colour:
  an honestly blank area, with its size recorded in `person_fraction`.
- **Auto-invert is global, but real slides are mixed-polarity.** A single deck
  frame can carry dark text on a light panel beside white text on a dark panel,
  and one invert decision cannot suit both. This is correct for a uniform
  blackboard and wrong for modern decks; polarity belongs per *region*, which
  is Phase 3's territory once the board router has segmented the frame.

## Routing the board to the right expert

A board is not one thing. A whiteboard carries a handwritten derivation beside
a printed-style formula table under a handwritten heading; a slide carries a
title, a paragraph, a photograph and a caption. Phase 3 originally routed and
read a *frame*, which assumes otherwise.

That assumption survived the slide deck and collapsed on the first handwritten
lecture. TrOCR returned invented English prose ("receives a research statement
in California") and pix2tex a degenerate repeating string. Neither model was
broken: TrOCR recognises **one line** and pix2tex **one equation**, and neither
is a detector. They were handed the wrong unit of work.

So the unit is now a **region**, found by classical layout analysis in
[vision/regions.py](lecturelens/vision/regions.py): remove ruled lines, split
into columns, smear characters into lines, merge lines into blocks. Each region
is routed and read on its own, and an area-weighted roll-up rebuilds a
frame-level reading so the fusion layer can work at either granularity.

Four decisions carry the quality, and each was wrong first and is now pinned by
a test:

- **Merge tolerance is measured against typical line height**, never against
  the boxes being merged. Scaling it to the taller box makes merging
  self-reinforcing - every merge widens its own tolerance - and one whiteboard
  collapsed into a single region covering 96% of the frame.
- **A column gutter is judged over text lines, not pixel columns.** A word
  space is empty for the full height of the board too; what distinguishes a
  gutter is that it is empty on *every* line, while a word space is covered by
  the lines above and below it.
- **A hand-drawn divider wobbles**, so a strictly 1px-wide kernel found the
  board's own frame edge and missed the line the lecturer actually drew.
  `find_rules` smears by a few pixels first. The rule's *y-extent* is recorded
  too: a divider usually spans part of the height, and treating it as a
  full-height cut sliced the formula underneath it.
- **Boxes merge side by side as well as stacked.** Joining only vertically left
  58 single-glyph regions of median size 60x60px on the reference deck, which
  CLIP quite reasonably called equations and pix2tex turned into `\mathbb{Z}`.

Measured on the reference deck, these took it from 161 regions to 92, with the
median region 78% larger.

## What Phase 3 measures

Every number below comes from `python scripts/inspect_phase3.py`, which reads
the cache and runs no models, and is written to
[evaluation/results/phase3_report.txt](evaluation/results/phase3_report.txt).

**Board router, on 45 held-out hand-labelled region crops.** The crops were
labelled by hand and never trained on; `skip` crops (board edges, blank strips,
slide furniture) are excluded as unanswerable under a four-class taxonomy.

| Router | Accuracy | Macro-F1 |
| --- | --- | --- |
| v1 CLIP zero-shot | **73.3%** | **0.739** |
| v2 MobileNetV3, fine-tuned | 46.7% | 0.440 |
| v2 MobileNetV3, frozen backbone | 48.9% | 0.417 |

**v2 is worse, so v1 stays in production** and `board_router.version` remains
`clip_zero_shot`. This is the result, not a setback: distillation cannot exceed
its teacher, the teacher is itself only 73% accurate, and 125 training crops is
far too few to fine-tune 2.5M parameters - training loss falls to 0.06 while
held-out accuracy stays flat. Freezing the backbone helps marginally and does
not close the gap. v2 collapses 16 of 18 printed crops into `equation`.

What would change the verdict is data, not architecture: the brief's 300-500
*human*-labelled crops rather than 170 crops carrying a teacher's noisy labels.
The labelling app now has a region tab for exactly that.

**OCR, on 13 hand-transcribed boards**, before and after transcript-guided
correction:

| Scored over | CER | WER |
| --- | --- | --- |
| text regions only | **19.1%** | 33.6% |
| every region | 216.0% | 73.0% |

Board text started this phase at **40.3% CER** and reached 19.1% by fixing
three things, each found by measuring what *kind* of error it was rather than
by reading code. The error turned out to be overwhelmingly **missing** text:
nine of thirteen boards returned under 80% of their transcribed length, and one
returned nothing at all.

| Fix | CER |
| --- | --- |
| starting point | 40.3% |
| diagram labels counted as board text | 28.4% |
| + PaddleOCR boxes un-rotated, lines ordered, empty reads retried | **19.1%** |

- **Diagram labels were being discarded.** Axis names, "Object", "Mirror 1" -
  the diagram expert already read them with the text engine, and the text
  projection threw them away. Board 11, whose entire text slide was routed to
  the diagram expert as one region, returned nothing at all; it now returns
  105% of its reference length.
- **PaddleOCR's document-orientation stage rotated small crops.** Built for
  scanned pages, it decided a 475x124 slide crop was rotated, recognised the
  text correctly and returned the geometry with x and y swapped. Sorting into
  reading order was therefore meaningless and a two-line bullet joined
  backwards - "size as the object. / The image is same" - which scored 48.6%
  CER on board 4 with every individual word correct. That board is now at
  10.1%. A geometric safety net backs the constructor flags up, since they are
  version-dependent: a detection cannot be taller than the image it was found
  in, so boxes that only fit transposed were transposed.
- **An empty read was accepted as a blank board.** Routing confidence does not
  predict these - the regions were routed confidently - so the retry triggers
  on the *output* instead. Empty regions went from 8 to 0, and mean reading
  confidence from 0.77 to 0.90.

Both are reported because neither alone is honest. The hand transcriptions are
prose, so a caption the router mislabels as an equation comes back as LaTeX and
counts as pure insertion - a real failure, but a *routing* failure. Scoring text
against text isolates the reader; scoring everything shows what reaches the
notes. The gap between 40% and 280% is the router's equation over-prediction,
and it is the single biggest open problem in this phase.

**A caveat on the correction row.** The transcriptions record the text *visible
in the preprocessed image*, clipped characters included, so that OCR quality is
measured apart from cropping and occlusion losses. That convention structurally
penalises correction: where the lecturer's body hid the first letter of
"spherical" the truth says "pherical", and repairing it scores as an error
while being obviously right for a reader. Four of the five corrections applied
are repairs of exactly that kind, and the fifth ("lation" to "location", where
the real word is "Relation") is genuinely wrong. So the stage reads as
net-negative on CER - 19.1% to 19.2% - while improving the notes, and
`eval_ocr.py` reports helped/harmed counts and the correction list beside the
aggregate rather than the aggregate alone.

### Known limitations

- **`handwriting` has no gold examples.** Across three lectures, handwritten
  content is almost always mathematical, so it routes to `equation`. The class
  is not wrong, it is unexercised by this corpus.
- **The marker tray is its own region.** It is furniture, not content; isolating
  it stops it contaminating the derivation, but excluding it belongs in the
  Phase 2 crop.
- **Equation over-prediction.** CLIP calls small text fragments - a caption, an
  Instagram handle - equations, and pix2tex turns them into LaTeX noise.

## What Phase 4 measures

The transcript router tags every cleaned sentence with its discourse class, so
the notes can separate "what was explained" from "what to remember", drop the
sponsor read, and highlight the exam hints. Reproduce with
`python scripts/inspect_phase4.py`, written to
[evaluation/results/phase4_report.txt](evaluation/results/phase4_report.txt).

**A sixth class.** The brief names five. A sixth, `explanation`, is the
background class, and it is not padding: the five describe *marked* moves a
lecturer makes, and most of a lecture is none of them. Phase 4 has to tag every
sentence, and with only five labels ordinary exposition must be called a
definition or a derivation - which floods the classes that matter and leaves
"filter off-topic, highlight exam hints" meaning nothing.

**Labels without an LLM.** No API key is configured, so the bootstrap comes
from labelling functions ([nlp/weak_labels.py](lecturelens/nlp/weak_labels.py))
rather than an LLM. For a project that must be reproducible that is arguably the
better substitute: it runs offline for free, and a wrong label traces to the
rule that caused it. 146 sentences were then hand-labelled as a gold set, and
**every number below is measured against those human labels, never against the
rules that trained the model.**

Evaluation is 3-fold cross-validated rather than a single split, because with
`exam_hint` appearing three times in the whole corpus a single split leaves a
class at n=1, where F1 is either 0 or 1 and means neither.

| Variant | Accuracy | Macro-F1 | off_topic F1 | exam_hint F1 |
| --- | --- | --- | --- | --- |
| Labelling functions alone | 58.9% | 0.603 | 0.73 | 0.50 |
| v1 TF-IDF + LogReg | 68.5% | 0.437 | **0.00** | **0.00** |
| v2 DistilBERT, fine-tuned | 68.5% | 0.462 | 0.22 | **0.00** |
| **Hybrid: rules + v1 (shipped)** | **71.9%** | **0.647** | **0.73** | **0.50** |

**v2 does not earn its 250MB.** Under the same protocol it ties v1 on accuracy
and gains 0.025 macro-F1, still cannot predict an exam hint, and is *worse* than
v1 on definitions (0.56 against 0.67) - one of the four classes the hybrid
actually delegates to a model. An earlier single split had v2 ahead 68.1% to
59.7%, which was a bad draw for v1 rather than a real difference; it is the
reason both are cross-validated here. Reproduce with
`--cross-validate --distilbert`.

The two approaches fail in opposite directions, and that is the finding. The
model wins where generalisation is needed - derivation F1 0.79 against the
rules' 0.57 - and **never once predicts off-topic or exam hint**, because those
classes have 7 and 3 examples in the whole corpus. They are also the two
classes the pipeline acts on, so a router scoring 0.00 on both fails the phase
whatever its accuracy says. And they are exactly what a cue phrase is good for:
a sponsor read is signalled by "subscribe" and no amount of context changes it.

So the shipped router decides each class by whichever method measurably wins on
it: rules for off-topic and exam hints, the model for everything else. Each
label records which produced it. Accuracy alone would have hidden this - it
rates the model above the rules while the model is blind to both classes the
phase exists to serve.

### Known limitations

- **`off_topic` and `exam_hint` are too rare to learn.** The model fits them
  perfectly in training and generalises to neither. The rules carry them, and
  more labelled lectures - not a better model - is what would change that.
- **The hand labels subsume the rule-flagged sentences**, so weak supervision
  currently adds no training rows beyond them. Its value here was as a
  *sampler*: it surfaced the rare classes to be labelled, which is active
  learning rather than data programming.
- **Filtering is recorded, not applied.** Off-topic sentences are flagged and
  kept: the router is wrong often enough that discarding its input would be
  irreversible, and a dropped sentence leaves a hole in the word-level timeline
  everything downstream aligns against.

## What Phase 5 measures

The fusion layer puts both branches in one structure per section: the spoken
sentences with their discourse labels, the board regions read off the screen,
and the links between them. Reproduce with `python scripts/inspect_phase5.py`,
written to
[evaluation/results/phase5_report.txt](evaluation/results/phase5_report.txt).

**A keyframe is the end of a state, not an instant.** Phase 2 saves the frame
just before each change, when the board is fullest, so its content accumulated
over the interval *before* it. A board is therefore placed by its span rather
than its timestamp - and the span is capped, because on a sparsely sampled
stretch the snapshot at the end can be a different slide entirely from what was
on screen earlier. Board 16 of the reference lecture spans 722-896s and its
image is the outro card; uncapped, a mention at 762s resolved to an outro while
the lecturer was discussing the lens formula.

| Lecture | Boards attached | Sections with a board |
| --- | --- | --- |
| Ray optics (slides, 17 boards) | 100% | 92% |
| Calculus (whiteboard, 7 boards) | 100% | 73% |
| Limits (dark board, 4 boards) | 100% | 40% |

Section coverage tracks keyframe density, and the Khan lecture shows the floor
of this approach: four board states across eleven minutes cannot describe ten
topic sections, and the honest output is that six of them have no board rather
than a board attached on a technicality.

### Cross-modal references, and why the rate is not the metric

The obvious number - how many deictic mentions got linked to something -
rewards exactly the wrong behaviour. A resolver that links every "this formula"
to the nearest region scores 100% and is useless. Before the span cap this
pipeline scored 38/40, and hand-checking showed most of the links were wrong.

So the gold set
([reference_links_OgbBtDCNELA.json](data/labels/reference_links_OgbBtDCNELA.json))
records, for each adjudicable mention, either the board being pointed at *or*
that the referent was never captured - which makes abstention a scorable
answer:

| Metric | Value |
| --- | --- |
| Precision (of links made, how many are right) | **100%** (7/7) |
| Recall (of referents that were captured, how many found) | **100%** (7/7) |
| Abstention accuracy (no referent captured, correctly left alone) | **100%** (3/3) |

Getting there took two corrections worth recording, because both were cases of
the measurement being wrong rather than the model.

**The sample was the hardest tenth of the lecture.** The first figure, 33%, came
from five adjudicated mentions - all of them *typed* ("this formula", "that
diagram"). Typed mentions point at formulas, which are exactly what a keyframe
sampler misses, so they are the hardest references in the lecture and a
precision drawn from them alone describes the worst case as if it were the
average. Untyped mentions ("over here") were excluded as unjudgeable at four
boards per lecture; once coverage was guaranteed they became judgeable, and all
five of them resolve correctly. Widening the sample from 5 to 10 moved the
measured precision from 40% to 70% without changing a line of resolver code.

**The score could not gate, and topic could.** Over those ten mentions the
blended score does not separate good links from bad - a wrong link scored 0.691
against a correct one at 0.667 - because class, timing, size and legibility are
all satisfied by the wrong board. Raising the floor would have discarded more
correct links than wrong ones. What separates them cleanly is whether the
lecturer is talking about that board at all:

| | Topical overlap with the board |
| --- | --- |
| Correct links (7) | 0.17 - 0.54 |
| Should have abstained (3) | 0.00 - 0.12 |

So topic is a second, independent gate rather than another term in the blend.
That closed the remaining three errors and took abstention from 0/3 to 3/3.

**The threshold is fitted, not validated.** It sits in a gap observed on these
same ten mentions, from one lecture. The mechanism is sound - a board the
lecturer is not discussing shares little vocabulary with what they are saying -
but a held-out adjudication on a second lecture is what would turn that from an
argument into evidence, and it has not been done.

A held-out check did surface one real failure. On the Khan lecture the board is
digital handwriting that OCR barely reads - its recovered "text" is `a`, `O`,
`4` - so topical overlap came out at zero and the gate declined nine of
thirteen mentions, not because the lecturer had moved on but because the board
could not be read. A board now needs five readable words before its vocabulary
counts as evidence at all; below that the answer is "cannot judge", which is
treated as no evidence either way rather than as evidence against.

The original diagnosis still holds and is why coverage mattered more than
scoring: references point at content keyframes never captured, and the resolver
cannot link to a slide that was never sampled. Guaranteeing the board is
observed at least once a minute is what made most of these references
answerable at all - one mention went from correctly-unresolvable to
correctly-resolved purely because a frame at 778s now exists showing the lens
formula the lecturer was describing.

Three things carry that improvement, each pinned by a test:

- **Scores are normalised by what a mention can achieve.** An untyped "over
  here" has no head noun and cannot earn the class points, so on a raw scale it
  capped at half a typed mention's score and one floor rejected almost every
  untyped link - 14 of 15 on the Khan lecture - for no reason but phrasing.
- **A collapsed reading loses to a good one.** A region whose OCR degenerated
  is still a region, and linking to it produces a reference that is technically
  resolved and useless.
- **Freshness decays across a span**, because content visible at the keyframe
  may not have been written when the span began.

### The merge is confidence-weighted, one way

A board reading can be confidently wrong - a decoder loop produces fluent
LaTeX - and nothing downstream can tell. The transcript cannot fabricate in the
same way. So low-confidence board text is marked as needing corroboration, and
`transcript_support` measures the share of its words the lecturer actually said
nearby. A weak reading the speech backs up is kept; a weak reading nobody said
aloud is flagged. Equations are exempt: nobody reads LaTeX aloud, and scoring
them would read as doubt the transcript was never able to express.

Nothing is discarded here. Off-topic sentences stay, flagged; low-confidence
board items stay, flagged. Phase 6 decides what to *show*, and can only decide
well if this layer hands it evidence rather than a verdict.

### Where Phase 5 stands

Measured on two of the three reference lectures. The third - the handwritten
calculus whiteboard - is **parked at the board-reading stage**, deliberately
and with its reason recorded:

pix2tex takes roughly ten minutes per region on CPU for handwritten maths, and
the output it produces there is the collapsed LaTeX `latex_plausibility`
already scores at 0.48 and the retry then overrides with PaddleOCR. Thirteen
minutes bought one board of fifteen. Routing oversized regions away from
pix2tex (`ocr.equation.max_area_fraction`) removed the worst of it - 19 of its
32 equation regions cover more than a quarter of the board, one of them 76% -
but the mid-sized regions remain the bottleneck.

This lecture carries no hand transcriptions and no reference adjudication, so
parking it changes none of the measured numbers above; it would have added a
third coverage data point and nothing else. The right home for it is a GPU, as
the brief anticipates for the heavy models, where pix2tex runs in seconds. Its
keyframes, board images and routing decisions are cached and complete - only
`ocr`, `align` and `fuse` are outstanding, and
`scripts/rerun_ocr.sh` finishes it unattended.

## What Phase 6 produces

One command turns a lecture into four artefacts:

```bash
python -m lecturelens.pipeline "https://youtu.be/..." --output notes/
# notes.md  notes.pdf  notes_full.md  notes_full.pdf
```

The notes expert consumes the *fused* section rather than raw text, which is
what makes the output notes instead of a shorter transcript. Off-topic speech
is excluded, exam hints are quoted verbatim (a hint paraphrased is a hint
lost), board items carry their trust level, and equations reach the PDF as
equations - rendered through headless Chromium and MathJax rather than
WeasyPrint, which needs the GTK runtime and cannot typeset LaTeX.

**Two documents, not one.** `notes_full.md` is the record of the lecture: one
section per keyframe-derived segment, a timestamp on each, the transcript
folded underneath. That is faithful, and it is not what anyone revises from -
the animated history lecture came to 11,577 words across 37 headings. So
`notes.md` is the study document: the same material regrouped into topics,
one timestamp per topic, no transcripts, one glossary at the end. It runs
62-75% shorter across the four reference lectures. Nothing enters it that was
not already in the full record, which is what every claim in it can be traced
back to - `lecturelens/experts/study.py` says why that separation is the
thing holding the reorganisation honest. `scripts/rebuild_notes.py` rebuilds
both from cached notes without re-running the pipeline.

| Artefact | On the reference lecture |
| --- | --- |
| `notes.md` | 4 topics, 1,700 words, 8 figures |
| `notes_full.md` | 12 sections, 64 equations, 36 diagrams, 3 exam hints |
| `notes.pdf` | 2.0MB, diagrams embedded, equations typeset |
| `notes_full.pdf` | the same record, with every timestamp and transcript |

### Reading the output found what measuring had not

Every earlier phase was validated with numbers. Notes are the first artefact a
person reads, and reading one exposed four faults that every metric had passed
over:

- **the summary was its own source.** `max_summary_sentences: 6` against a
  seven-sentence section returns the section. Length scales with the source
  now, with the config as a ceiling.
- **the intro and the "smash that like button" outro were published under
  "Exam hints at a glance".** The hybrid router's docstring claims off-topic
  takes precedence over exam hints; the weighted vote never implemented it, so
  two exam cues outvoted one off-topic cue. Fixing it improved Phase 4 on its
  own measure - hybrid accuracy 71.9% to 73.3%, macro-F1 0.647 to 0.707,
  off-topic F1 0.73 to 0.92, exam-hint F1 0.50 to 0.67 - which was re-measured
  rather than assumed, since those rules feed training as well as inference.
- **OCR fragments were presented as board content** ("C", "2 2 0 0") and the
  presenter's handle appeared on every section. Recurrence cannot catch a
  watermark: OCR reads it differently on each frame, which splits the count,
  and gap-filled keyframes make genuine content recur too. Shape catches it,
  and generalises - the calculus boards carry a URL instead.
- **a diagram caption listed seventeen OCR fragments**, repeating the slide it
  captioned.

### What was cut, and why it is written down

The pipeline used to produce a quiz and a concept map as well, and both were
removed during development rather than left half-working. Neither is in the
code now, so neither is claimed above.

**The quiz** generated multiple-choice questions whose Bloom's level followed
the discourse label - a `definition` asked you to remember, a `derivation` to
apply - with distractors drawn by embedding similarity inside a band, and any
question that could not fill the band dropped rather than padded. It worked.
It was cut because it was the weakest part of the output and the one nobody
reading the notes wanted, and keeping it would have meant maintaining a
second quality bar across every change to the notes. The brief asks for a
human rating of quiz items, and that requirement is knowingly unmet as a
result; see the Phase 8 section.

**The concept map** drew relations from spaCy's dependency parse, keeping
only edges with a lecture key term at one end. Without that filter the graph
filled with "angle -> make -> ray". Recall was bounded by the parser -
`en_core_web_sm` tags "converges" as a noun in "a convex lens converges
parallel rays", so that sentence contributed nothing - and silence was the
right failure there, since inventing an edge from a bad parse puts a false
claim on the map. It was cut for the same reason as the quiz: it was a second
artefact competing for attention with the one that matters.

Both are recoverable from the git history if they are ever wanted back.

### Known limitations

- **Key terms are noisy.** KeyBERT returns n-grams like "normal laws" and
  "left person". They are filtered before publication now - a phrase has to
  appear contiguously in the lecture to survive - which halved the list and
  is counted by the notes quality checker as `phantom key terms`.
- **The LLM summariser needs a key.** `notes.summarizer: llm` calls Groq
  through [lecturelens/llm_client.py](lecturelens/llm_client.py) and is given
  *both* the transcript section and the board content, as separate labelled
  blocks — the board marked as OCR output, so recognition errors are read past
  rather than reproduced as the lecturer's words. Without `GROQ_API_KEY` in
  `.env` the stage falls back to TextRank and reports *that* in its stats,
  rather than labelling a TextRank summary as an LLM's; a test enforces it,
  because that one mislabelling would quietly corrupt the Phase 8 comparison.
  Groq's free tier is enough: a lecture is about a dozen requests against a
  limit of roughly 30 a minute.
- **Summary quality is measured, on one lecture.** ROUGE and BERTScore need
  human reference notes, and notes written by the same system being scored
  are not evidence. One lecture has them; the brief asks for 10-15. See the
  Phase 8 sections for what that does and does not support.

## What Phase 7 adds

```bash
streamlit run app/streamlit_app.py
```

Paste a YouTube URL or upload a file, watch it work, then read the result in
three tabs: **Your notes**, **Pictures** and **Jump to a part**, the last of
which links back into the video at the right second.

The app deliberately says as little about the machine as it can. An earlier
version offered a **Summariser** dropdown containing `textrank` and `bart`, a
**Device** dropdown containing `cuda`, and a progress bar reading `Phase 3 ·
ocr_correct — Fix OCR with transcript-guided vocabulary`. All of that is
true and none of it belongs in front of somebody who wants notes from a
lecture. The fourteen stages are shown as the four things the system is
actually doing - listening, watching the board, reading what is written,
writing the notes - and the choices sit behind an **Advanced** panel with
working defaults.

The app offers any lecture already in `data/cache/` before it offers to process
a new one, which is the difference between a demo that opens and a demo that
needs five minutes of transcription first.

Two decisions are worth stating:

- **The UI holds no logic.** Everything that decides anything — which lectures
  can be opened, what to say for an artefact that is missing, what happens when
  a stage throws — lives in
  [lecturelens/app_support.py](lecturelens/app_support.py) and is tested. A
  Streamlit script reruns top to bottom on every click, so anything written
  inside it is awkward to test and easy to break without noticing.
- **One stage failing does not empty the page.** A lecture whose board cannot
  be read still shows the notes from its audio, and the app says which stage
  failed and why. Phase 3 parked one lecture at board reading for exactly this
  reason, so this is not hypothetical.

`scripts/smoke_app.py` drives the app in a real browser with Playwright and
fails if any tab shows a traceback. An HTTP 200 proves only that the shell was
served — a Python exception inside a Streamlit script still returns 200, with
an empty page.

### Live mode

```bash
python -m lecturelens.live_runner --id monday-thermo --minutes 50
```

Captures an online class as it happens: audio from a **loopback of the system's
own output**, so it hears the meeting app rather than the room, and the screen
every few seconds, which for an online class is the board. Every minute it
transcribes that chunk on its own and shifts the times into lecture time; every
five minutes it writes `ingest.json`, `transcribe.json` and `keyframes.json` in
the same shape the offline stages produce and re-runs the stages from `clean`
onward. Nothing downstream knows it is live — the notes
come out of the same components, and the app opens the result like any other
lecture, because it is just another cache directory.

Three things genuinely had to change for a stream, and each is a place where
the offline code could not simply be reused:

- **The change threshold has no future to average over.** Phase 2 decides what
  counts as a board change from the whole video's distribution of SSIM drops,
  because the absolute size of a drop does not transport between videos — on a
  real lecture a wipe scored 0.07 where a fixed cutoff demanded 0.15 and caught
  nothing. At minute three of a live class there is no minute forty, so the same
  outlier rule runs over a **trailing window** of recent scores. It needs a
  warm-up before it means anything, and during that warm-up the periodic
  max-gap rule is what keeps the board observed.
- **Peak-finding is gone.** Offline, one wipe spans two samples and the local
  maximum picks the better of them. Live cannot see the next sample yet, so the
  minimum-gap rule does that job — blunter, and one comparison late.
- **The refresh cannot run the board branch.** Reading the board takes minutes
  on a CPU, and a refresh that outlasts its own interval would never finish
  before the next began. So in-class refreshes run the text branch and the
  board is read once at the end, when there is no clock. `--board-every-update`
  is there for a machine that can afford it.

A fourth difference only showed up on the first real run, and is worth stating
because it limits what live notes contain. Leaving the board stages out of the
refresh list does not skip them: every stage falls back to computing its own
input, so `align` asked for `ocr_correct`, which asked for `ocr`, which went
looking for the video file that live capture never produces — and the first
replay crashed there. The chain is now satisfied with empty board results
marked `live_pending`, so **the notes shown during class are from the audio
alone** and the board is read once at the end. `live_pending` exists because
"the board has not been read yet" and "the board was read and was blank" are
different facts, and the app says which one it is.

Reading only the *new* boards at each refresh would be better than either, and
is the obvious next change: it needs `stage_ocr` to cache per board rather than
all-or-nothing, which is a change to Phase 3, not Phase 7.

Live capture also loses the lecturer removal, because that works by replacing
the lecturer's pixels with the same board seen a moment earlier and only the
saved PNGs survive — the frames in between were never recorded. For a shared
screen there is usually no lecturer in front of the board, so the single-frame
path (crop, CLAHE, auto-invert) is the right fallback rather than a compromise.

Two smaller faults that only writing the tests found: the max-gap rule was
seeded in the far past, so every class opened by saving its *second* screenshot
— before the window had warmed up and before there was anything worth keeping;
and the refresh has to clear the cache for the stages it re-runs, because
`clean` otherwise hands back the transcript as it stood five minutes ago and
the notes never grow.

**How this is verified, and what is not verified.** The two device drivers are
protocols, so `scripts/simulate_live.py` replays a recorded lecture as a live
class: audio from a WAV instead of a loopback, screenshots from frames of the
MP4 instead of a monitor, everything else the production path — the same
chunking, the real speech expert, the same change detection, the same artefacts,
the same stages on a timer. That covers all of live mode except
`LoopbackAudio.record` and `MonitorScreen.grab`. It cannot show that
`soundcard` returns *this* machine's output rather than silence, and no test
can; only holding a class shows that.

### Reading a board on a GPU

Some board reading is impractical on a laptop CPU. On the handwriting lecture
`fSBg_3qTmwI`, pix2tex took roughly **ten minutes per region**, and that lecture
has 32 equation regions — about five hours. That lecture was parked at board
reading for Phases 3–5 rather than left to run.

[notebooks/board_reading_gpu.ipynb](notebooks/board_reading_gpu.ipynb) runs just
the four stages that need the GPU — `ocr`, `ocr_correct`, `align`, `fuse` — on a
Colab T4:

```bash
python scripts/make_gpu_bundle.py --id fSBg_3qTmwI   # -> a 37 MB zip
# upload it to the notebook, run it, download the results
python scripts/make_gpu_bundle.py --id fSBg_3qTmwI --unpack fSBg_3qTmwI_gpu_results.zip
```

The video is not uploaded. Keyframe extraction and board preprocessing already
ran locally, so the bundle carries the *processed* crops, the package itself —
so the notebook runs the same code rather than a copy that has drifted — and
the cached transcript stages that OCR correction and fusion need.

The non-obvious part is paths. The cache stores absolute paths, which are
correct locally and useless on another machine: a Windows path does not resolve
on Colab's Linux, so the first bundle would have failed on every board it tried
to read. They are rewritten relative on the way out and absolute on the way
back, and `--unpack` keeps whatever was there as `*.before_gpu.json`, because
these overwrite stage outputs and a GPU run that turns out worse needs a way
back. `source_keyframe` is deliberately left absolute: it is provenance, written
and never read.

Colab was chosen over the machine's own RTX 3050 for a dull reason worth
recording — installing a CUDA build of torch needs 3–4 GB and the disk had 3.2
GB free. The T4's 16 GB of VRAM also beats the 3050's 4 GB.

## Future work

Deliberately deferred, in the order worth doing:

1. **Reference notes for the other three processed lectures** (31 sections,
   about an hour in `app/labeling_app.py`). Takes the summariser comparison
   from one chapter to four lectures across two subjects and two languages,
   which is the difference between a direction and a result.
2. **The remaining 18 board transcriptions.** Thirteen exist, all from one
   lecture; `scripts/make_transcription_bundle.py` and
   `scripts/make_share_pack.py` prepare the rest. This also supplies the
   first `slide_text`, without which the OCR correction stage cannot be
   measured at all.
3. **Reference notes for 10-15 lectures**, which needs six more videos put
   through the pipeline first.
4. **Quiz generation and the concept map**, cut during development and
   recoverable from the git history. The brief's quiz rating depends on
   them.
5. **A vision-LLM worth the comparison.** Qwen2-VL-2B ran on the CPU because
   the 2B weights do not fit in this machine's 4.3 GB of VRAM. A larger
   model, or the same one on a real GPU, would say more about whether the
   specialist stack earns its complexity than a 2B model's three failure
   modes do.

## Install

Python 3.11 is the target; **3.12 works and is what this machine uses**. Python
3.14 does *not* work yet — mediapipe, paddlepaddle and pix2tex have no 3.14
wheels.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -m playwright install chromium    # PDF export engine
copy .env.example .env     # then fill in GROQ_API_KEY
```

GPU is optional throughout — every stage runs on CPU with small models. Heavy
steps (Whisper medium, BART, TrOCR, router fine-tuning) can be run on Colab via
the notebooks in [notebooks/](notebooks/).

Windows notes — three substitutions were needed, all to avoid system-level
installs:

- **PDF export uses headless Chromium, not WeasyPrint.** WeasyPrint needs the
  GTK runtime (an admin installer, and the most common cause of install
  failures on Windows) and still cannot typeset LaTeX. Chromium ships via
  `playwright install chromium` with no system libraries and renders MathJax,
  so equations from the pix2tex expert appear as real equations in the PDF.
- **ffmpeg comes from `static-ffmpeg`**, resolved at runtime by
  [lecturelens/media.py](lecturelens/media.py), which prefers a real ffmpeg on
  PATH if you have one. It must provide *both* `ffmpeg` and `ffprobe` — yt-dlp
  refuses to post-process without the latter, which rules out the
  ffmpeg-only `imageio-ffmpeg`.
- **Audio is decoded to a numpy array before Whisper sees it.** faster-whisper
  1.2.1 calls `av.open(..., metadata_errors=...)`, a keyword current PyAV
  removed, and no PyAV old enough to accept it builds on Python 3.12.
  `media.decode_audio` reads the PCM itself, so that code path is never taken.
- `paddlepaddle` is a large wheel; if it conflicts during install, install it on
  its own afterwards.

## Usage

```bash
python -m lecturelens.pipeline --help                 # options
python -m lecturelens.pipeline --status               # which stages are built
python -m lecturelens.pipeline "https://youtu.be/..." # run on a lecture
python -m lecturelens.pipeline lecture.mp4 --from-stage notes
```

Inputs: a YouTube URL, a local video/audio file (`.mp4`, `.mkv`, `.mp3`, `.wav`),
or a transcript (`.vtt`, `.srt`, `.txt`). A live online class is captured by
`python -m lecturelens.live_runner` — see [Live mode](#live-mode).

Every stage caches its result to `data/cache/<video_id>/`, so re-running a
lecture only does the work that is missing. `--no-cache` forces a recompute.

## Configuration

All model names and thresholds live in [config.yaml](config.yaml) — Whisper size,
SSIM threshold, frame interval, segmentation depth, router versions, fuzzy-match
cutoff, summariser choice, LLM provider. Nothing is hardcoded.

API keys live only in `.env` (see [.env.example](.env.example)) and are never
read from `config.yaml`; a test enforces this.

## Layout

| Path | What it holds |
| --- | --- |
| [lecturelens/ingestion/](lecturelens/ingestion/) | YouTube, file upload, live capture |
| [lecturelens/vision/](lecturelens/vision/) | Keyframe extraction, board preprocessing |
| [lecturelens/experts/](lecturelens/experts/) | The expert implementations and [base.py](lecturelens/experts/base.py) |
| [lecturelens/routers/](lecturelens/routers/) | Board router and transcript router |
| [lecturelens/nlp/](lecturelens/nlp/) | Cleaning, segmentation, OCR correction, keywords, reference resolution |
| [lecturelens/fusion/](lecturelens/fusion/) | Timestamp alignment and confidence-weighted merging |
| [lecturelens/export/](lecturelens/export/) | Markdown and PDF output |
| [lecturelens/evaluation/](lecturelens/evaluation/) | CER/WER, router metrics, ROUGE/BERTScore |
| [app/](app/) | Streamlit app and the board-crop labelling tool |
| [notebooks/](notebooks/) | Colab notebooks for router fine-tuning |
| [tests/](tests/) | Unit tests |

## The expert interface

Every expert implements the same contract, so any expert can be swapped or
evaluated in isolation — see [lecturelens/experts/base.py](lecturelens/experts/base.py):

```python
@dataclass
class ExpertOutput:
    modality: str      # speech | printed | handwriting | equation | diagram | text
    content: Any       # text / LaTeX / image path / structured dict
    confidence: float  # 0..1, used by the fusion layer
    start: float       # seconds into the video
    end: float
    meta: dict

class Expert(ABC):
    name: str
    def process(self, item) -> ExpertOutput: ...
```

Experts load their models lazily on first `process`, so building the pipeline is
cheap and `--help` never touches a checkpoint.

## Annotating

Two labelling pages, both Streamlit, both with no Save button - the action
*is* the save, written through a temporary file, so closing the browser
loses nothing.

```bash
streamlit run app/labeling_app.py      # region and sentence classes
streamlit run app/transcribe_app.py    # board text, for CER/WER
```

The transcription page shows two pictures per board and asks for two
readings, which is the part worth understanding before using it. The top
image is what OCR was handed; type what you can *see* there, clipped words
left clipped. The bottom image is the least-occluded real frame of the same
board; type what the slide actually *says*. Most slides are clean and the
two are identical - there is a button for that.

The second reading exists because without it the correction stage cannot be
measured at all. Its job is restoring characters the image lost, so scored
against the first reading alone every success counts as an error. Fill the
sheets with `scripts/make_transcription_bundle.py` first.

## Tests

```bash
python -m pytest -q
```

## Build status

Run `python -m lecturelens.pipeline --status` for the live list.

- [x] **Phase 0** — scaffold, config, cache, expert interface, CLI
- [x] **Phase 1** — audio branch: transcript, cleaning, topic segmentation
- [x] **Phase 2** — video branch: SSIM keyframes, board preprocessing
- [x] **Phase 3** — region segmentation, board router, OCR experts, OCR correction
- [x] **Phase 4** — transcript router (discourse classification)
- [x] **Phase 5** — fusion layer
- [x] **Phase 6** — notes and export (quiz and concept map cut; see below)
- [x] **Phase 7** — Streamlit app and live mode
- [x] **Phase 8** — evaluation suite; `scripts/reproduce_all.py` runs all
      ten measurements green in about six minutes. Two of them rest on
      less annotation than the brief asks for, and the gaps are named
      under **What Phase 8 does not cover**.

## What Phase 8 found

**The board earns its place, by a little.** Six configurations against the
one lecture that has hand-written reference notes
(`evaluation/results/summariser_comparison.txt`):

| summariser | speech only | + board | ROUGE-1 gain |
| --- | --- | --- | --- |
| TextRank | 30.9% | 31.4% | +0.5 |
| BART | 28.9% | **32.4%** | **+3.5** |
| LLM (integrated) | 28.2% | 28.8% | +0.6 |

Two things in that table are uncomfortable and both are real. The board
helps every summariser, which is the architecture's central claim and the
margin is thin for two of the three. And **TextRank, which cannot
hallucinate because it only selects sentences the lecturer said, beats the
LLM on every ROUGE column.** That is partly an artefact - an extractive
summariser reuses the source's wording, and ROUGE counts shared n-grams -
but it is exactly why the extractive baseline is kept. BERTScore separates
them by less than a point, which, read against the controls, is no
separation at all.

**OCR depends far more on the lecture than on the reader.** Thirty-one
hand-transcribed board frames across four lectures, scored against what was
visible in the image the readers were given:

| Lecture | Frames | CER | What the board is |
| --- | --- | --- | --- |
| Economics | 6 | **12.4%** | slides projected on a blackboard |
| Physics | 13 | 19.3% | printed slides, high contrast |
| History | 6 | 25.0% | slides with map artwork behind the text |
| History (animated) | 6 | **52.6%** | animated captions over illustration |

A factor of four between the easiest and the hardest, with the same three
readers and the same router behind all of them. Any single-lecture CER for
this pipeline - including the 19.3% this project quoted for weeks - says
more about the slide deck than about the OCR.

**A specialist stack against a general vision model**
(`evaluation/results/vision_ocr.txt`). Qwen2-VL-2B reading whole boards,
against the router sending crops to TrOCR, a printed-text reader and
pix2tex, on the same thirteen transcribed frames:

| | mean CER | median CER |
| --- | --- | --- |
| pipeline (routed OCR) | 19.3% | 18.4% |
| Qwen2-VL-2B | 50.3% | **17.3%** |

Read both columns. On a typical board the vision model is *slightly ahead*.
The gap in the mean is not accuracy, it is reliability: it answered two
boards with a bounding box instead of text, walked into a decoding loop on
a third, and on the lens slide read the lens-maker equation correctly and
then explained it - adding that μ is "the power of the lens", which it is
not, on a board that never said so. A router sending crops to narrow readers
is not better at reading than a 2B vision model. It is better at never doing
something else instead.

## What Phase 8 does not cover

Four of the brief's evaluation requirements are not met, and it is worth
being exact about which, because three of them are short of data rather than
short of code.

**Quiz rating is not done, and will not be.** The brief asks for a human
rating of quiz items on relevance, correctness and difficulty. Quizzes were
removed from the pipeline during development, so there is nothing to rate.
This is a deliberate narrowing of scope rather than an oversight, and the
generator is still in the git history if it is ever wanted back.

**Board transcriptions: 31, against the ~30 the brief asks for** - met,
and across four lectures rather than one. Eighteen of them were typed by a
second person from `scripts/make_share_pack.py`, which matters beyond the
count: the thirteen originals and the notes they score were produced by the
same two parties, and these were not.

**Reference notes: 1 lecture against the 10-15 the brief asks for.** The
summariser comparison runs and its table is in
`evaluation/results/summariser_comparison.txt`, but six configurations
scored on one chapter is a direction, not a result: any gap could be the
chapter. That one reference has been reviewed and confirmed by its author,
so the scores are not provisional - they are simply from one lecture.

One detail cuts the other way, and it is worth stating because it makes the
board's measured benefit a floor rather than a ceiling. The reference was
written from the lecture itself, and the board carries content the speech
does not. Anything a summariser recovered only from the board is therefore
absent from the reference and scores as a miss. The +3.5 ROUGE-1 that BART
gains from the board is what survives that handicap. The writing tool in
`app/labeling_app.py` now shows the board alongside the transcript, so later
references will not carry it.

**Both references now exist, and the answer is modest.** Eighteen of the
transcriptions carry `slide_text` - what the slide actually said - as well
as what was visible in the cropped image, which is the only pairing that can
judge the correction stage: scored against the visible text alone, every
character it correctly restores counts as an error. Measured against the
slide, correction moves CER from 27.2% to 27.2% on the history slides and
leaves the other two lectures unchanged, with WER down 0.6 points. It never
makes things worse on any lecture, which the guards were built for, and it
fires on 8 tokens across 31 frames. The cross-modal repair works where it
fires and it fires rarely.
