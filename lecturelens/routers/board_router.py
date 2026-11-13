"""The board router: which expert should read this board image?

This is a gating network, not a classifier bolted on for decoration - its output
decides which OCR expert runs, so its mistakes propagate directly into the notes.
Sending handwriting to a printed-text engine returns confident nonsense, and
sending an equation to a text engine loses the mathematics entirely.

Two versions, by design:

- **v1, CLIP zero-shot.** Works on day one with no labelled data. Each class is
  described by a prompt and the image is matched against them in CLIP's joint
  embedding space.
- **v2, fine-tuned MobileNetV3.** Trained once board crops have been labelled
  (see app/labeling_app.py and notebooks/). Smaller, far faster, and - the
  point of the exercise - measurably better than zero-shot on our own data.

Both expose the same `predict` so swapping them changes nothing downstream, and
`evaluation/eval_routers.py` can score them against each other.

A routing decision carries a confidence. Below `min_confidence` the router is
not trusted to pick one expert, and the caller is told to run more than one and
compare - a cheap hedge that avoids silently losing a board.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, asdict, field
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

LABELS = ("printed", "handwriting", "equation", "diagram")

# Prompts matter a great deal to zero-shot quality: CLIP compares the image
# against these sentences, so they must describe what the classes look like
# rather than name them. Several per class, averaged, is more stable than one.
DEFAULT_PROMPTS: dict[str, list[str]] = {
    "printed": [
        "a projected presentation slide with printed text",
        "a screenshot of typed text on a slide",
        "a lecture slide with a printed heading and bullet points",
    ],
    "handwriting": [
        "a photo of a blackboard with handwritten words in chalk",
        "handwritten notes on a whiteboard",
        "cursive handwriting written on a board",
    ],
    "equation": [
        "a handwritten mathematical equation with fractions and symbols",
        "a blackboard showing a mathematical derivation",
        "algebraic formulas written on a board",
    ],
    "diagram": [
        "a hand-drawn diagram with arrows and labels",
        "a sketched graph with axes drawn on a board",
        "a labelled scientific figure drawn by hand",
    ],
}


@dataclass
class RoutingDecision:
    """Which expert to use for one board image, and how sure we are."""

    label: str
    confidence: float
    scores: dict[str, float] = field(default_factory=dict)
    router: str = "clip_zero_shot"
    ambiguous: bool = False          # True -> run several experts and compare

    @property
    def runners_up(self) -> list[str]:
        """Labels worth also trying, strongest first, when ambiguous."""
        ordered = sorted(self.scores, key=lambda k: -self.scores[k])
        return [label for label in ordered if label != self.label]

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "RoutingDecision":
        return cls(**data)


class BoardRouter:
    """Base class. Subclasses implement `predict_scores`."""

    name = "router"

    def __init__(self, labels: tuple[str, ...] = LABELS, min_confidence: float = 0.35):
        self.labels = tuple(labels)
        self.min_confidence = min_confidence

    def predict_scores(self, image) -> dict[str, float]:
        raise NotImplementedError

    def predict(self, image) -> RoutingDecision:
        scores = self.predict_scores(image)
        label = max(scores, key=lambda k: scores[k])
        confidence = scores[label]
        return RoutingDecision(
            label=label,
            confidence=float(confidence),
            scores={k: round(float(v), 4) for k, v in scores.items()},
            router=self.name,
            ambiguous=confidence < self.min_confidence,
        )

    def predict_batch(self, images) -> list[RoutingDecision]:
        return [self.predict(image) for image in images]


class ClipBoardRouter(BoardRouter):
    """Zero-shot routing by matching the image against per-class prompts."""

    name = "clip_zero_shot"

    def __init__(
        self,
        model_name: str = "openai/clip-vit-base-patch32",
        prompts: dict[str, list[str]] | None = None,
        labels: tuple[str, ...] = LABELS,
        min_confidence: float = 0.35,
        device: str = "cpu",
    ):
        super().__init__(labels=labels, min_confidence=min_confidence)
        self.model_name = model_name
        self.device = device
        self.prompts = prompts or {k: DEFAULT_PROMPTS[k] for k in labels}
        self._model = None
        self._processor = None
        self._text_features = None

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import CLIPModel, CLIPProcessor

        log.info("loading CLIP %s on %s", self.model_name, self.device)
        self._processor = CLIPProcessor.from_pretrained(self.model_name)
        self._model = CLIPModel.from_pretrained(self.model_name).to(self.device)
        self._model.eval()
        self._torch = torch

        # Encode the prompts once. Each class becomes the mean of its prompt
        # embeddings, which is steadier than relying on a single wording.
        flat: list[str] = []
        owners: list[str] = []
        for label in self.labels:
            for prompt in self.prompts[label]:
                flat.append(prompt)
                owners.append(label)

        inputs = self._processor(text=flat, return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            features = _features(self._model.get_text_features(**inputs))
        features = features / features.norm(dim=-1, keepdim=True)

        per_label = []
        for label in self.labels:
            rows = [i for i, owner in enumerate(owners) if owner == label]
            mean = features[rows].mean(dim=0)
            per_label.append(mean / mean.norm())
        self._text_features = torch.stack(per_label)

    def predict_scores(self, image) -> dict[str, float]:
        self._load()
        pil = _to_pil(image)

        inputs = self._processor(images=pil, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        # Everything stays inside no_grad: `logit_scale` is a Parameter, so
        # multiplying by it outside would re-attach gradients to an otherwise
        # detached tensor and break the conversion to numpy.
        with self._torch.no_grad():
            features = _features(self._model.get_image_features(**inputs))
            features = features / features.norm(dim=-1, keepdim=True)

            # CLIP's trained temperature, so the softmax is calibrated the way
            # the model was trained rather than arbitrarily peaked.
            scale = self._model.logit_scale.exp()
            logits = (scale * features @ self._text_features.T)[0]
            probabilities = logits.softmax(dim=-1).cpu().numpy()
        return {label: float(p) for label, p in zip(self.labels, probabilities)}


class MobileNetBoardRouter(BoardRouter):
    """v2: a MobileNetV3 fine-tuned on our own labelled board crops."""

    name = "mobilenet_v3"

    def __init__(
        self,
        checkpoint: str | Path,
        labels: tuple[str, ...] = LABELS,
        min_confidence: float = 0.35,
        device: str = "cpu",
    ):
        super().__init__(labels=labels, min_confidence=min_confidence)
        self.checkpoint = Path(checkpoint)
        self.device = device
        self._model = None

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from torchvision import models, transforms

        if not self.checkpoint.exists():
            raise FileNotFoundError(
                f"no board-router checkpoint at {self.checkpoint}; train one with "
                "notebooks/train_board_router.ipynb or keep board_router.version "
                "set to clip_zero_shot"
            )

        state = torch.load(self.checkpoint, map_location=self.device)
        labels = state.get("labels", list(self.labels))
        self.labels = tuple(labels)

        model = models.mobilenet_v3_small(weights=None)
        model.classifier[3] = torch.nn.Linear(
            model.classifier[3].in_features, len(self.labels)
        )
        model.load_state_dict(state["model_state"])
        model.to(self.device).eval()

        self._model = model
        self._torch = torch
        self._transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        log.info("loaded board router v2 from %s", self.checkpoint)

    def predict_scores(self, image) -> dict[str, float]:
        self._load()
        pil = _to_pil(image).convert("RGB")
        tensor = self._transform(pil).unsqueeze(0).to(self.device)
        with self._torch.no_grad():
            logits = self._model(tensor)[0]
        probabilities = logits.softmax(dim=-1).cpu().numpy()
        return {label: float(p) for label, p in zip(self.labels, probabilities)}


def _features(output):
    """Pull the projected embedding tensor out of a CLIP feature call.

    transformers 5.x returns a BaseModelOutputWithPooling from
    `get_text_features` / `get_image_features` where 4.x returned a bare
    tensor. Its `pooler_output` is the projected embedding (512-d for
    ViT-B/32, matching `config.projection_dim`), so it is the right field to
    use - and crucially it is in the shared space, so text and image remain
    comparable.
    """
    import torch

    if torch.is_tensor(output):
        return output
    for attribute in ("image_embeds", "text_embeds", "pooler_output"):
        value = getattr(output, attribute, None)
        if value is not None and torch.is_tensor(value):
            return value
    raise TypeError(f"cannot extract CLIP features from {type(output).__name__}")


def _to_pil(image):
    """Accept a path, a PIL image or an OpenCV BGR array."""
    from PIL import Image

    if isinstance(image, (str, Path)):
        return Image.open(image).convert("RGB")
    if isinstance(image, np.ndarray):
        # OpenCV hands us BGR; PIL expects RGB.
        if image.ndim == 3 and image.shape[2] == 3:
            return Image.fromarray(image[:, :, ::-1])
        return Image.fromarray(image)
    return image


def build_router(config, device: str = "cpu") -> BoardRouter:
    """Construct whichever router version the config asks for.

    Falls back to zero-shot if the fine-tuned checkpoint is missing, so a fresh
    clone runs without having trained anything.
    """
    version = config.get("board_router.version", "clip_zero_shot")
    labels = tuple(config.get("board_router.labels", LABELS))
    min_confidence = config.get("board_router.min_confidence", 0.35)

    if version == "mobilenet_v3":
        checkpoint = Path(config.get("board_router.mobilenet_checkpoint"))
        # Check here, not in the constructor. MobileNetBoardRouter loads its
        # weights lazily on first predict, so constructing it successfully says
        # nothing about whether the file exists - and the fallback below would
        # never run, turning a missing checkpoint into a crash in the middle of
        # a long pipeline run rather than a warning at startup.
        if checkpoint.exists():
            return MobileNetBoardRouter(
                checkpoint, labels=labels,
                min_confidence=min_confidence, device=device,
            )
        log.warning(
            "no board-router checkpoint at %s; falling back to CLIP zero-shot",
            checkpoint,
        )

    prompts = config.get("board_router.prompts", None)
    if prompts and all(isinstance(v, str) for v in prompts.values()):
        # config.yaml allows one prompt per label for brevity; accept that too.
        prompts = {k: [v] for k, v in prompts.items()}
    return ClipBoardRouter(
        model_name=config.get("board_router.clip_model"),
        prompts=prompts or None,
        labels=labels,
        min_confidence=min_confidence,
        device=device,
    )
