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
- [ ] **Phase 3** — board router, OCR experts, OCR correction
- [ ] **Phase 4** — transcript router (discourse classification)
- [ ] **Phase 5** — fusion layer
- [ ] **Phase 6** — notes, quiz, concept map, export
- [ ] **Phase 7** — Streamlit app and live mode
- [ ] **Phase 8** — evaluation suite
