"""Speech expert: audio -> timed transcript, via faster-whisper.

This is the first concrete Expert. It takes an audio path and returns one
ExpertOutput holding the whole transcript, with the per-segment and per-word
detail in `meta` for the cleaning stage to work on.

Two things worth noting:

- `word_timestamps=True` is requested because the cleaning stage is far more
  accurate with exact word times than with times interpolated across a chunk.
- Whisper's own `avg_logprob` is turned into the ExpertOutput confidence, so a
  badly-recorded lecture reports low confidence and the fusion layer can lean
  on the board instead.
"""

from __future__ import annotations

import logging
import math
import os
from pathlib import Path

from lecturelens.experts.base import Expert, ExpertOutput
from lecturelens.media import decode_audio
from lecturelens.schema import TimedWord, TranscriptSegment

log = logging.getLogger(__name__)


def _expose_torch_cuda_libraries() -> None:
    """Let CTranslate2 find the CUDA DLLs that torch already ships.

    faster-whisper runs on CTranslate2, which loads `cublas64_12.dll` and
    `cudnn64_9.dll` through the ordinary Windows DLL search. Those libraries
    are installed - inside `site-packages/torch/lib` - but that directory is
    not on the search path, so the load fails with

        RuntimeError: Library cublas64_12.dll is not found or cannot be loaded

    and it fails *during decoding*, not at construction, so the model reports
    itself happily loaded on cuda and then dies minutes into a lecture.

    Adding the directory is enough; nothing needs installing. A no-op off
    Windows, where the loader uses RPATH instead.
    """
    if os.name != "nt":
        return
    try:
        import torch

        lib = Path(torch.__file__).resolve().parent / "lib"
        if lib.is_dir():
            os.add_dll_directory(str(lib))
            log.debug("added %s to the DLL search path", lib)
    except Exception as exc:                               # noqa: BLE001
        # Never fatal: without this CUDA may fail, and the caller falls back
        # to the CPU, which is slower but correct.
        log.debug("could not expose torch CUDA libraries: %s", exc)


def logprob_to_confidence(avg_logprob: float) -> float:
    """Map Whisper's average log-probability onto 0..1.

    exp(avg_logprob) is the geometric mean token probability, which is already a
    sensible confidence. Whisper treats avg_logprob < -1.0 as a failed decode,
    so the useful range is roughly exp(-1)=0.37 upward; we rescale that to span
    0..1 so the fusion layer's thresholds have room to work.
    """
    probability = math.exp(max(-5.0, min(0.0, avg_logprob)))
    return max(0.0, min(1.0, (probability - 0.3) / 0.7))


class SpeechExpert(Expert):
    """faster-whisper wrapped in the Expert interface."""

    name = "speech"
    modality = "speech"

    def __init__(
        self,
        model_size: str = "small.en",
        device: str = "cpu",
        compute_type: str = "int8",
        beam_size: int = 5,
        vad_filter: bool = True,
        language: str | None = "en",
        initial_prompt: str | None = None,
        translate: bool = False,
        multilingual_model: str = "small",
    ):
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.beam_size = beam_size
        self.vad_filter = vad_filter
        self.language = language
        # Conditions decoding on the lecture's subject vocabulary; see
        # nlp/domain_vocab.py for why this matters so much.
        self.initial_prompt = initial_prompt or None
        # Whisper's `.en` checkpoints are English-only: given Hindi they do
        # not fail, they force it into English words and emit confident
        # nonsense. So a lecture that may not be English needs the
        # multilingual checkpoint, and `translate` says to ask Whisper for
        # English out of whatever goes in - which is what lets every later
        # stage, all of them English-only, work unchanged.
        self.translate = translate
        self.multilingual_model = multilingual_model
        self.detected_language: str | None = None
        self.translated = False
        self._model = None   # loaded on first process()

    @property
    def model(self):
        """Load the checkpoint on first use, not at construction."""
        if self._model is None:
            try:
                from faster_whisper import WhisperModel
            except ImportError as exc:  # pragma: no cover - dependency guard
                raise RuntimeError("faster-whisper is not installed") from exc

            compute_type = self.compute_type
            device = self.device
            if device == "cpu" and compute_type == "float16":
                # float16 is not supported on CPU; int8 is the usable choice.
                log.warning("float16 unavailable on CPU, falling back to int8")
                compute_type = "int8"
            elif device.startswith("cuda"):
                _expose_torch_cuda_libraries()
                if compute_type == "int8":
                    # The config ships int8 for the CPU default. float16 is
                    # the right choice on a GPU, and the config's own comment
                    # already said so without anything acting on it.
                    log.info("using float16 on %s rather than int8", device)
                    compute_type = "float16"

            # An .en checkpoint has no other language to translate from: it
            # was trained on English alone. Asking one to translate silently
            # produces English-shaped nonsense rather than an error, so the
            # swap happens here rather than being left to the config.
            size = self.model_size
            if self.translate and size.endswith(".en"):
                log.info(
                    "%s is English-only and cannot translate; using %s",
                    size, self.multilingual_model,
                )
                size = self.multilingual_model

            log.info("loading whisper %s on %s (%s)", size, device, compute_type)
            try:
                self._model = WhisperModel(
                    size, device=device, compute_type=compute_type
                )
            except Exception as exc:                       # noqa: BLE001
                # CUDA can be unusable for reasons that only surface here - a
                # missing CTranslate2 dependency, a busy card, a driver
                # mismatch. An hour of lecture is worth transcribing slowly;
                # it is not worth losing. The fallback is reported loudly
                # because a silent one looks like a mysteriously slow GPU.
                if not device.startswith("cuda"):
                    raise
                log.warning(
                    "whisper could not start on %s (%s: %s); falling back to "
                    "the CPU, which is slower but works",
                    device, type(exc).__name__, exc,
                )
                device, compute_type = "cpu", "int8"
                self._model = WhisperModel(
                    size, device=device, compute_type=compute_type
                )
            self.resolved_device = device
            self.resolved_model = size
            self.resolved_compute_type = compute_type
        return self._model

    def process(self, item: str | Path) -> ExpertOutput:
        """Transcribe one audio file."""
        audio_path = Path(item)
        if not audio_path.exists():
            raise FileNotFoundError(f"audio file not found: {audio_path}")

        log.info("transcribing %s", audio_path.name)
        # Decode ourselves rather than letting faster-whisper do it - see
        # media.decode_audio for why.
        audio = decode_audio(audio_path)

        task = "transcribe"
        language = self.language
        if self.translate:
            # Let Whisper decide. Pinning language="en" on Hindi audio is how
            # a lecture came back as "Rama Narayan Tevari, Johudek indentured
            # labourer, zaraunki's testimony kosunne" - English words forced
            # onto Hindi speech, fluent and meaningless.
            language = None
            task = "translate"

        segments_iter, info = self.model.transcribe(
            audio,
            beam_size=self.beam_size,
            language=language,
            task=task,
            vad_filter=self.vad_filter,
            word_timestamps=True,
            initial_prompt=self.initial_prompt,
            condition_on_previous_text=False,   # avoids repetition loops on lectures
        )
        self.detected_language = getattr(info, "language", None)
        # Whisper translates into English whatever the source, so English
        # audio under `translate` is simply transcribed. Recording which
        # happened keeps a translated transcript from being mistaken for an
        # original one later.
        self.translated = bool(self.translate and self.detected_language not in
                               (None, "en"))
        if self.translated:
            log.info("translating %s audio to English", self.detected_language)

        segments: list[TranscriptSegment] = []
        confidences: list[float] = []
        for seg in segments_iter:
            text = (seg.text or "").strip()
            if not text:
                continue
            confidence = logprob_to_confidence(getattr(seg, "avg_logprob", -0.3))
            confidences.append(confidence)

            words = [
                TimedWord(
                    text=w.word.strip(),
                    start=float(w.start),
                    end=float(w.end),
                    exact=True,
                )
                for w in (getattr(seg, "words", None) or [])
                if w.word and w.word.strip() and w.start is not None
            ]

            segments.append(
                TranscriptSegment(
                    text=text,
                    start=float(seg.start),
                    end=float(seg.end),
                    source="whisper",
                    confidence=confidence,
                    words=words,
                )
            )

        if not segments:
            log.warning("whisper produced no speech for %s", audio_path.name)

        overall = sum(confidences) / len(confidences) if confidences else 0.0
        return ExpertOutput(
            modality="speech",
            content=" ".join(s.text for s in segments),
            confidence=overall,
            start=segments[0].start if segments else 0.0,
            end=segments[-1].end if segments else 0.0,
            meta={
                "segments": [s.to_dict() for s in segments],
                "model": self.model_size,
                "language": getattr(info, "language", self.language),
                "language_probability": getattr(info, "language_probability", None),
                "audio_duration": getattr(info, "duration", None),
                "word_timestamps": True,
                "initial_prompt": self.initial_prompt,
                # A translated transcript is not a record of what was said,
                # it is a record of what it means. Anything later that quotes
                # the lecturer - exam hints are published verbatim - should be
                # able to tell, and so should anyone reading an evaluation
                # number computed from it.
                "task": "translate" if self.translate else "transcribe",
                "translated": self.translated,
                "source_language": self.detected_language,
            },
        )

    @classmethod
    def from_config(
        cls, config, device: str = "cpu", initial_prompt: str | None = None
    ) -> "SpeechExpert":
        return cls(
            model_size=config.get("speech.model", "small.en"),
            device=device,
            compute_type=config.get("speech.compute_type", "int8"),
            beam_size=config.get("speech.beam_size", 5),
            vad_filter=config.get("speech.vad_filter", True),
            language=config.get("speech.language", "en"),
            initial_prompt=initial_prompt,
            translate=config.get("speech.translate_to_english", False),
            multilingual_model=config.get("speech.multilingual_model", "small"),
        )


class CaptionExpert(Expert):
    """Wraps already-timed transcript segments in the same interface.

    YouTube captions and uploaded .vtt/.srt files skip Whisper entirely, but the
    rest of the pipeline should not have to care which route produced the
    transcript - so they arrive as an identically-shaped ExpertOutput.
    """

    name = "captions"
    modality = "speech"

    def process(self, item: list[TranscriptSegment]) -> ExpertOutput:
        segments = list(item)
        if not segments:
            raise ValueError("no transcript segments to wrap")
        confidence = sum(s.confidence for s in segments) / len(segments)
        return ExpertOutput(
            modality="speech",
            content=" ".join(s.text for s in segments),
            confidence=confidence,
            start=segments[0].start,
            end=segments[-1].end,
            meta={
                "segments": [s.to_dict() for s in segments],
                "model": segments[0].source,
                "word_timestamps": any(s.words for s in segments),
            },
        )
