"""A vision-language model reading the board, as a baseline for the pipeline.

The brief asks for the specialist OCR stack to be compared against a
vision-LLM, and the comparison is worth making honestly rather than as a
formality. The pipeline's approach is three narrow models behind a router -
TrOCR for handwriting, a printed-text reader, pix2tex for equations - each
given one region at a time. The baseline here is one general model given the
whole board and asked what it says.

**Why this model.** `Qwen2-VL-2B-Instruct` is supported natively by
`transformers`, so nothing is downloaded and executed to use it. Florence-2
is the obvious alternative and was rejected for that reason: it ships its own
modelling code, which `trust_remote_code=True` runs on this machine.

**Why the CPU.** At float16 the 2B weights are about 4.4 GB and the GPU here
has 4.3 GB. Thirteen transcribed boards is a small enough job that slow is
fine and running out of VRAM halfway is not.

**What it is read against.** The *preprocessed* board, the same image the
pipeline's own readers were given. Handing the vision model a clean original
frame and the pipeline a cropped, inverted, contrast-stretched one would
measure preprocessing, not reading.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from pathlib import Path

log = logging.getLogger(__name__)

DEFAULT_MODEL = "Qwen/Qwen2-VL-2B-Instruct"

#: Longest side the board is resized to before the model sees it. A 1600px
#: board becomes thousands of visual tokens, and on a CPU that is minutes per
#: image for detail no reader uses.
MAX_SIDE = 1024

#: Deliberately plain, and it took a measurement to find out why it has to
#: be. The careful version - "Transcribe every word of text visible in this
#: lecture slide, exactly as written, preserving reading order..." - made
#: the model answer `(10,10),(992,987)`: the word "transcribe" puts Qwen2-VL
#: into its grounding mode, where it returns the bounding box of the text
#: rather than the text. "Read all the text in this image." returns the
#: board. A longer prompt is not a better one.
PROMPT = "Read all the text in this image."

#: It still falls into grounding mode sometimes - on 2 of 13 physics boards,
#: both of them diagram-heavy - and answers with a box even to the plain
#: prompt. These are tried in turn when that happens, because a baseline
#: reported without giving it a fair attempt flatters the thing it is being
#: compared against.
FALLBACK_PROMPTS = (
    "What does the text on this slide say?",
    "List every word written on this slide, line by line.",
)

#: A reply that is nothing but coordinate pairs - `(494,478),(792,879)` -
#: is a bounding box, not a reading.
_COORDINATES = re.compile(r"^[\s(),\d.]+$")


def looks_like_coordinates(text: str) -> bool:
    """Did the model answer with a bounding box instead of the text?"""
    stripped = (text or "").strip()
    return bool(stripped) and bool(_COORDINATES.match(stripped))


#: A reading is degenerate when one short line is most of it. Boards do
#: repeat a word, so this is deliberately far out: the loop that prompted it
#: repeated a single phrase forty times.
MAX_REPEAT_SHARE = 0.4
MIN_LINES_TO_JUDGE = 6


def looks_degenerate(text: str) -> bool:
    """Has decoding fallen into a loop?"""
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    if len(lines) < MIN_LINES_TO_JUDGE:
        return False
    counts = Counter(lines)
    line, n = counts.most_common(1)[0]
    return n / len(lines) > MAX_REPEAT_SHARE and n >= 4


class VisionLLMReader:
    """Reads board images with a general vision-language model.

    Loaded once and reused: the weights take a couple of minutes to come off
    disk, which would otherwise be paid per board.
    """

    def __init__(self, model_id: str = DEFAULT_MODEL, device: str = "cpu",
                 max_new_tokens: int = 512):
        self.model_id = model_id
        self.device = device
        self.max_new_tokens = max_new_tokens
        self._model = None
        self._processor = None

    def load(self) -> bool:
        """-> False when the model cannot be loaded, so a caller can skip."""
        if self._model is not None:
            return True
        try:
            import torch
            from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
        except ImportError as exc:
            log.warning("vision-LLM baseline unavailable (%s)", exc)
            return False
        try:
            self._processor = AutoProcessor.from_pretrained(self.model_id)
            dtype = torch.float16 if self.device == "cuda" else torch.float32
            model = Qwen2VLForConditionalGeneration.from_pretrained(
                self.model_id, dtype=dtype)
            self._model = model.to(self.device).eval()
        except Exception as exc:
            log.warning("vision-LLM baseline could not load %s (%s)",
                        self.model_id, exc)
            self._model = None
            return False
        return True

    def _ask(self, image, prompt: str) -> str:
        import torch

        messages = [{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": prompt}]}]
        text = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        inputs = self._processor(text=[text], images=[image],
                                 return_tensors="pt").to(self.device)

        with torch.no_grad():
            generated = self._model.generate(
                **inputs, max_new_tokens=self.max_new_tokens, do_sample=False,
                # Greedy decoding on a diagram-heavy board walked into a
                # loop: one slide came back as "**Focal length**" forty
                # times over, 1844 characters against a hundred of
                # reference, which scored 1714% CER and made the whole
                # baseline's mean meaningless.
                repetition_penalty=1.15, no_repeat_ngram_size=12)
        # Only the newly generated part; the prompt comes back with it.
        new_tokens = generated[0][inputs["input_ids"].shape[1]:]
        return self._processor.decode(
            new_tokens, skip_special_tokens=True).strip()

    def read(self, image_path: str | Path) -> str:
        """The text this model finds on one board image."""
        if not self.load():
            return ""

        from PIL import Image

        image = Image.open(str(image_path)).convert("RGB")
        if max(image.size) > MAX_SIDE:
            scale = MAX_SIDE / max(image.size)
            image = image.resize(
                (int(image.width * scale), int(image.height * scale)),
                Image.LANCZOS)

        for attempt, prompt in enumerate((PROMPT,) + FALLBACK_PROMPTS):
            answer = self._ask(image, prompt)
            if not looks_like_coordinates(answer) and not looks_degenerate(answer):
                if attempt:
                    log.info("vision-LLM needed prompt %d for %s",
                             attempt + 1, Path(image_path).name)
                return answer
        log.warning("vision-LLM answered with a bounding box for %s on every "
                    "prompt", Path(image_path).name)
        return ""
