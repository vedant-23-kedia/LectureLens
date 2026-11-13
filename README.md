# LectureLens

A multi-expert, multimodal NLP system that turns a lecture video into structured
study notes, timestamped chapters, a quiz and a concept map — using both what the
lecturer **says** and what they **write on the board**.

Most lecture summarisers listen only to the audio, and lose every equation,
diagram and worked derivation. LectureLens reads the board as a second modality
and fuses the two.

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
  Notes expert | Quiz expert | Concept-map expert  ->  notes.md, notes.pdf,
                                                        quiz.json, concept_map.html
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

| Scored over | CER before | CER after | WER before | WER after |
| --- | --- | --- | --- | --- |
| text regions only | 40.6% | **40.3%** | 49.6% | **48.2%** |
| every region | 280.3% | 280.1% | 71.0% | 69.6% |

Both are reported because neither alone is honest. The hand transcriptions are
prose, so a caption the router mislabels as an equation comes back as LaTeX and
counts as pure insertion - a real failure, but a *routing* failure. Scoring text
against text isolates the reader; scoring everything shows what reaches the
notes. The gap between 40% and 280% is the router's equation over-prediction,
and it is the single biggest open problem in this phase.

Correction helped 4 boards, harmed 1 and left 8 unchanged. The one it harmed
matters more than the aggregate: a correction that raises CER invents board
content, so `evaluation/eval_ocr.py` counts helped and harmed separately rather
than letting a mean hide them.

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
or a transcript (`.vtt`, `.srt`, `.txt`). Live online classes are supported in
Phase 7.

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
- [ ] **Phase 5** — fusion layer
- [ ] **Phase 6** — notes, quiz, concept map, export
- [ ] **Phase 7** — Streamlit app and live mode
- [ ] **Phase 8** — evaluation suite
