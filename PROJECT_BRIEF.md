# LectureLens — Project Brief

## What we are building
LectureLens is a **multi-expert, multimodal NLP system** that turns a lecture video into structured study notes and a quiz.
It uses BOTH what the lecturer **says** (audio) and what the lecturer **writes on the board / shows on slides** (video frames).

Inputs supported:
1. YouTube URL
2. Uploaded lecture video/audio (.mp4, .mkv, .mp3, .wav) or transcript (.vtt, .srt, .txt)
3. Live online class (system audio + screen capture) — bonus, last phase

Outputs:
- Section-wise notes: "What was explained" + "What was on the board" (text, LaTeX equations, diagram images) + key terms + exam hints
- Timestamped chapters (linking back to the video time)
- Quiz (MCQs at different Bloom's taxonomy levels) + flashcards
- Concept map of the lecture
- Export as Markdown and PDF

This is an **NLP project first**. Do not replace the NLP components with a single LLM call. LLMs are allowed as one expert or as a comparison, but routers, OCR correction, discourse classification, segmentation, and evaluation must be real NLP/ML components we build and measure.

---

## Architecture

```
Lecture video
  |-- Speech expert (faster-whisper) -> transcript cleaning -> topic segmentation
  |        `-- Transcript router (discourse classifier):
  |              Definition / Example / Derivation / Exam hint / Off-topic
  |
  `-- Keyframe extraction (OpenCV + SSIM) -> board preprocessing
           `-- Board router (image classifier):
                 |-- Printed text expert  (PaddleOCR)
                 |-- Handwriting expert   (TrOCR)
                 |-- Equation expert      (pix2tex -> LaTeX)
                 `-- Diagram expert       (keep image crop + short caption)
                       |
                 OCR correction (NLP: transcript-guided vocabulary + fuzzy matching)

                         | both branches
  Fusion layer
    - align board items to transcript sections by timestamp
    - cross-modal reference resolution ("this formula", "look here" -> board item at that time)
    - confidence-weighted merging (low OCR confidence -> trust transcript more)
                         |
  Output experts:  Notes expert | Quiz expert | Concept-map expert
```

### Key design rules
- **Every expert implements the same interface** so experts are swappable and testable:
  ```python
  @dataclass
  class ExpertOutput:
      modality: str          # "speech", "printed", "handwriting", "equation", "diagram", "text"
      content: Any           # text / LaTeX / image path / structured dict
      confidence: float      # 0..1
      start: float           # seconds
      end: float             # seconds
      meta: dict

  class Expert(ABC):
      name: str
      def process(self, item) -> ExpertOutput: ...
  ```
- **Routers are our own trained models** (the gating networks):
  - Board router: starts as zero-shot (CLIP) so the pipeline works on day one, then replaced by a fine-tuned MobileNetV3 once labelled data exists.
  - Transcript router: baseline TF-IDF + Logistic Regression, then fine-tuned DistilBERT. Labels can be bootstrapped with an LLM, then human-corrected.
- Everything configurable from `config.yaml` (model names, thresholds, SSIM threshold, frame interval, LLM provider).
- GPU is **optional**. Code must run on CPU with small models; heavy steps (Whisper, BART, TrOCR, training) should also run on Google Colab.
- Cache intermediate results (transcript, keyframes, OCR output) to disk per video ID so we don't recompute.
- API keys only in `.env` (never hardcode). Provide `.env.example`.

---

## Tech stack
- Python 3.11 target. **Local env is 3.12** (3.11 is not installed on this machine; 3.14 lacks wheels for mediapipe/paddleocr/pix2tex).
- Ingestion: `youtube-transcript-api`, `yt-dlp`, `soundcard` (live audio), `mss` (screen capture for live mode)
- Speech: `faster-whisper`
- Text cleaning: `deepmultilingualpunctuation`, `spaCy`
- Segmentation / similarity: `sentence-transformers` (all-MiniLM-L6-v2)
- Vision: `opencv-python`, `scikit-image` (SSIM), `mediapipe` (remove lecturer from board frames)
- OCR experts: `paddleocr`, `transformers` (TrOCR `microsoft/trocr-base-handwritten`), `pix2tex`
- Routers: `torch`, `torchvision` (MobileNetV3), `transformers` (CLIP zero-shot, DistilBERT), `scikit-learn`
- OCR correction: `rapidfuzz`
- Summarization: `sumy` (TextRank baseline), `transformers` (BART `facebook/bart-large-cnn`), LLM via Groq API (model name in config)
- Keywords / concepts: `keybert`
- Quiz: T5 question generation (`valhalla/t5-base-qg-hl`) or LLM, distractors via sentence-transformers
- Concept map: spaCy + LLM relation extraction -> `networkx` / `pyvis`
- Evaluation: `rouge-score`, `bert-score`, `jiwer` (CER/WER), `scikit-learn` metrics
- App: `streamlit`
- Export: `markdown`, `weasyprint`
- Optional comparison only: a vision LLM (e.g. Gemini) reading the board directly

---

## Folder structure
```
lecturelens/
  ingestion/      youtube.py, upload.py, live.py
  vision/         keyframes.py, board_preprocess.py
  experts/        base.py, speech.py, ocr_printed.py, ocr_handwriting.py,
                  ocr_equation.py, diagram.py, notes.py, quiz.py, concept_map.py
  routers/        board_router.py, transcript_router.py
  nlp/            cleaning.py, segmentation.py, ocr_correction.py,
                  keywords.py, cross_modal_refs.py
  fusion/         aligner.py, fusion.py
  export/         markdown_export.py, pdf_export.py
  evaluation/     eval_ocr.py, eval_summary.py, eval_routers.py
  pipeline.py     # runs everything end to end
app/              streamlit_app.py, labeling_app.py
data/
  raw/            downloaded videos/audio
  cache/          per-video intermediate outputs
  labels/         board_crops/, transcript_sentences.csv
notebooks/        Colab notebooks for training routers
tests/
config.yaml
.env.example
requirements.txt
README.md
```

---

## Phases (build in this order)

Work **one phase at a time**. At the end of each phase: run it on a real lecture, show me the output, list what works and what doesn't, and wait for my go-ahead before starting the next phase.

### Phase 0 — Setup
- Repo structure, `requirements.txt`, `config.yaml`, `.env.example`, README skeleton
- `Expert` base class + `ExpertOutput` dataclass
- **Done when:** `python -m lecturelens.pipeline --help` runs.

### Phase 1 — Audio branch
- YouTube transcript fetch (with timestamps); fallback: `yt-dlp` audio + faster-whisper
- Upload support (video/audio/.vtt/.srt)
- Cleaning: punctuation restoration, filler-word removal, sentence splitting
- Topic segmentation with sentence embeddings (TextTiling-style similarity drops) -> sections with start/end times
- **Done when:** a YouTube lecture URL produces a cleaned, sectioned, timestamped transcript saved to cache.

### Phase 2 — Video branch: keyframes
- Sample frames every N seconds, detect board changes with SSIM, save the frame **just before** each big change (max board content)
- Board preprocessing: crop board region, combine several frames / MediaPipe person mask to remove the lecturer, CLAHE contrast, invert for blackboards
- **Done when:** a lecture video produces a clean set of timestamped board images.

### Phase 3 — Board router + OCR experts + OCR correction
- Board router v1: CLIP zero-shot -> {printed, handwriting, equation, diagram}
- Experts: PaddleOCR, TrOCR (line-level), pix2tex, diagram (save crop + caption)
- Labelling tool (`app/labeling_app.py`) to label 300-500 board crops; Colab notebook to fine-tune MobileNetV3 -> board router v2
- OCR correction: build vocabulary from transcript words near that timestamp + KeyBERT terms, fuzzy-match (rapidfuzz) and fix OCR words
- **Done when:** each keyframe returns routed, corrected OCR output; we can report router accuracy and CER before vs after correction.

### Phase 4 — Transcript router (discourse classification)
- Labels: Definition / Example / Derivation / Exam hint / Off-topic
- Bootstrap labels with an LLM -> human-correct ~500 sentences in the labelling tool
- Baseline TF-IDF + LogReg, then fine-tune DistilBERT; report precision/recall/F1 per class
- **Done when:** every transcript sentence is tagged; off-topic is filtered and exam hints are highlighted.

### Phase 5 — Fusion layer
- Align board items to transcript sections by timestamp
- Cross-modal reference resolution: detect deictic phrases ("this formula", "this diagram", "as written here") and link them to the board item visible at that time
- Confidence-weighted merge (OCR confidence vs transcript)
- **Done when:** each section has a merged structure: spoken content + board items + links between them.

### Phase 6 — Output experts
- Notes expert: three summarizers to compare — TextRank (baseline), BART, LLM. LLM gets BOTH the transcript section and the board content.
- Quiz expert: MCQs at Bloom's levels (remember / understand / apply), distractors via embeddings
- Concept-map expert: extract concepts + relations -> interactive graph
- Export notes to Markdown and PDF
- **Done when:** one command turns a lecture into notes.md, notes.pdf, quiz.json, concept_map.html.

### Phase 7 — App + live mode
- Streamlit app: paste YouTube URL or upload -> progress per stage -> tabs for Notes / Board / Quiz / Concept map / Chapters
- Live mode (bonus): capture system audio (soundcard loopback) + screen (mss) in chunks, update notes every ~5 minutes, finalize at end
- **Done when:** full demo works from the browser.

### Phase 8 — Evaluation
- OCR: CER/WER on ~30 manually transcribed board frames, before vs after OCR correction; also vs vision-LLM comparison
- Routers: accuracy, confusion matrix, per-class F1 (baseline vs fine-tuned)
- Summaries: ROUGE + BERTScore against manually written notes for 10-15 lectures (TextRank vs BART vs LLM, with and without board content)
- Quiz: human rating 1-5 (relevance, correctness, difficulty)
- Save all tables/plots to `evaluation/results/` for the report
- **Done when:** one script reproduces every number and chart.

---

## How to work with me
- Explain what you're about to build in each phase in plain language before writing large amounts of code.
- Keep code modular and simple; prefer fewer dependencies when a lighter option works equally well.
- Write small tests in `tests/` for each module.
- Don't silently skip a component or replace it with an LLM call — if something is too hard, tell me and suggest an alternative.
- Use a short real lecture (5-10 min, with board writing) as the standard test input for every phase.
