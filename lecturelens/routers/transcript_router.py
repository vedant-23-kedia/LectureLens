"""The transcript router: what *kind* of thing is this sentence?

The second gating network. Each cleaned sentence is tagged

    definition | example | derivation | exam_hint | off_topic

which is what lets the notes separate "what was explained" from "what to
remember for the exam", and lets the off-topic filter drop the sponsor read and
the subscribe plea instead of summarising them as physics.

Two versions, exactly as with the board router, so the fine-tuned model has
something to be measured against:

- **v1, TF-IDF + logistic regression.** A linear bag-of-words baseline. Fast,
  interpretable - its coefficients can be read off as the phrases that signal
  each class - and surprisingly hard to beat on cue-phrase tasks like this one,
  because the classes really are signalled by phrases.
- **v2, fine-tuned DistilBERT.** Contextual, so it can catch a definition
  phrased without any of the usual cues.

Both implement `predict` and `predict_batch`, so `evaluation/eval_routers.py`
scores them identically.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, asdict, field
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

# The brief names five classes. A sixth, `explanation`, is added as the
# background class and it is not padding: the five describe *marked* moves a
# lecturer makes, and most of a lecture is none of them - it is ordinary
# exposition ("the ray comes in at this angle and goes out at that angle").
#
# Phase 4 has to tag *every* sentence. With only five labels that sentence must
# be called a definition or a derivation, which is false, and the cost is paid
# twice: the classes that matter get flooded with ordinary speech, and
# "off-topic is filtered, exam hints are highlighted" stops working because
# those classes no longer mean anything. Keeping a background class is what
# lets the five stay precise.
LABELS = (
    "definition", "example", "derivation", "exam_hint", "off_topic",
    "explanation",
)

#: The five the brief asks us to act on; `explanation` is everything else.
MARKED_LABELS = LABELS[:5]


@dataclass
class DiscourseDecision:
    label: str
    confidence: float
    scores: dict[str, float] = field(default_factory=dict)
    router: str = "tfidf_logreg"
    ambiguous: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


class TranscriptRouter:
    name = "router"

    def __init__(self, labels: tuple[str, ...] = LABELS, min_confidence: float = 0.4):
        self.labels = tuple(labels)
        self.min_confidence = min_confidence

    def predict_scores(self, text: str) -> dict[str, float]:
        raise NotImplementedError

    def predict(self, text: str) -> DiscourseDecision:
        scores = self.predict_scores(text)
        label = max(scores, key=lambda k: scores[k])
        confidence = scores[label]
        return DiscourseDecision(
            label=label,
            confidence=float(confidence),
            scores={k: round(float(v), 4) for k, v in scores.items()},
            router=self.name,
            ambiguous=confidence < self.min_confidence,
        )

    def predict_batch(self, texts: list[str]) -> list[DiscourseDecision]:
        return [self.predict(text) for text in texts]


class TfidfLogRegRouter(TranscriptRouter):
    """Baseline: character- and word-level TF-IDF into logistic regression."""

    name = "tfidf_logreg"

    def __init__(
        self,
        labels: tuple[str, ...] = LABELS,
        min_confidence: float = 0.4,
        max_features: int = 20000,
    ):
        super().__init__(labels=labels, min_confidence=min_confidence)
        self.max_features = max_features
        self.pipeline = None

    def build(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline, FeatureUnion

        return Pipeline([
            ("features", FeatureUnion([
                # Word n-grams carry the cue phrases ("for example", "is called").
                ("word", TfidfVectorizer(
                    ngram_range=(1, 2), min_df=1, sublinear_tf=True,
                    max_features=self.max_features, strip_accents="unicode",
                )),
                # Character n-grams add robustness to the ASR's spelling slips,
                # which word features would treat as entirely unseen tokens.
                ("char", TfidfVectorizer(
                    analyzer="char_wb", ngram_range=(3, 5), min_df=2,
                    sublinear_tf=True, max_features=self.max_features,
                )),
            ])),
            ("clf", LogisticRegression(
                max_iter=2000,
                # The classes are very unbalanced - most lectures are mostly
                # explanation with a few exam hints - so without this the model
                # would simply learn the majority class.
                class_weight="balanced",
                C=4.0,
            )),
        ])

    def fit(self, texts: list[str], labels: list[str]) -> "TfidfLogRegRouter":
        self.pipeline = self.build()
        self.pipeline.fit(texts, labels)
        # Plain str, not numpy's: sklearn hands back np.str_, which survives
        # comparison but is not JSON-serialisable, so it would fail only later
        # when a stage tried to cache its own output.
        self.labels = tuple(str(c) for c in self.pipeline.named_steps["clf"].classes_)
        log.info("trained %s on %d sentences", self.name, len(texts))
        return self

    def predict_scores(self, text: str) -> dict[str, float]:
        if self.pipeline is None:
            raise RuntimeError("router is not trained; call fit() or load()")
        probabilities = self.pipeline.predict_proba([text])[0]
        return {label: float(p) for label, p in zip(self.labels, probabilities)}

    def predict_batch(self, texts: list[str]) -> list[DiscourseDecision]:
        """Vectorise once for the whole batch rather than per sentence."""
        if self.pipeline is None:
            raise RuntimeError("router is not trained")
        matrix = self.pipeline.predict_proba(texts)
        decisions = []
        for row in matrix:
            scores = {label: float(p) for label, p in zip(self.labels, row)}
            label = max(scores, key=lambda k: scores[k])
            decisions.append(DiscourseDecision(
                label=label,
                confidence=scores[label],
                scores={k: round(v, 4) for k, v in scores.items()},
                router=self.name,
                ambiguous=scores[label] < self.min_confidence,
            ))
        return decisions

    def top_features(self, n: int = 8) -> dict[str, list[str]]:
        """The word features that most push towards each class.

        Reading these is the cheapest sanity check there is: if the model has
        latched onto something absurd, it shows up here immediately.
        """
        if self.pipeline is None:
            return {}
        union = self.pipeline.named_steps["features"]
        word = dict(union.transformer_list)["word"]
        names = word.get_feature_names_out()
        classifier = self.pipeline.named_steps["clf"]

        out: dict[str, list[str]] = {}
        for i, label in enumerate(self.labels):
            coefficients = classifier.coef_[i][: len(names)]
            top = np.argsort(coefficients)[::-1][:n]
            out[label] = [str(names[j]) for j in top]
        return out

    def save(self, path: str | Path) -> None:
        import joblib

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"pipeline": self.pipeline, "labels": list(self.labels)}, path)
        log.info("saved %s to %s", self.name, path)

    @classmethod
    def load(cls, path: str | Path, min_confidence: float = 0.4) -> "TfidfLogRegRouter":
        import joblib

        state = joblib.load(path)
        router = cls(labels=tuple(state["labels"]), min_confidence=min_confidence)
        router.pipeline = state["pipeline"]
        return router


class DistilBertRouter(TranscriptRouter):
    """v2: fine-tuned DistilBERT sequence classifier."""

    name = "distilbert"

    def __init__(
        self,
        model_dir: str | Path | None = None,
        base_model: str = "distilbert-base-uncased",
        labels: tuple[str, ...] = LABELS,
        min_confidence: float = 0.4,
        device: str = "cpu",
        max_length: int = 128,
    ):
        super().__init__(labels=labels, min_confidence=min_confidence)
        self.model_dir = Path(model_dir) if model_dir else None
        self.base_model = base_model
        self.device = device
        self.max_length = max_length
        self._model = None
        self._tokenizer = None

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        source = str(self.model_dir) if self.model_dir and self.model_dir.exists() \
            else self.base_model
        if source == self.base_model:
            raise FileNotFoundError(
                f"no fine-tuned DistilBERT at {self.model_dir}; train it with "
                "scripts/train_transcript_router.py or keep "
                "transcript_router.version set to tfidf_logreg"
            )

        log.info("loading %s from %s", self.name, source)
        self._tokenizer = AutoTokenizer.from_pretrained(source)
        self._model = AutoModelForSequenceClassification.from_pretrained(source)
        self._model.to(self.device).eval()
        self._torch = torch

        config_labels = getattr(self._model.config, "id2label", None)
        if config_labels and len(config_labels) == len(self.labels):
            self.labels = tuple(
                config_labels[i] for i in sorted(config_labels)
            )

    def predict_scores(self, text: str) -> dict[str, float]:
        return self.predict_batch([text])[0].scores

    def predict_batch(self, texts: list[str], batch_size: int = 32):
        self._load()
        decisions: list[DiscourseDecision] = []
        for offset in range(0, len(texts), batch_size):
            batch = texts[offset : offset + batch_size]
            inputs = self._tokenizer(
                batch, return_tensors="pt", padding=True,
                truncation=True, max_length=self.max_length,
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with self._torch.no_grad():
                logits = self._model(**inputs).logits
            for row in logits.softmax(dim=-1).cpu().numpy():
                scores = {label: float(p) for label, p in zip(self.labels, row)}
                label = max(scores, key=lambda k: scores[k])
                decisions.append(DiscourseDecision(
                    label=label,
                    confidence=scores[label],
                    scores={k: round(v, 4) for k, v in scores.items()},
                    router=self.name,
                    ambiguous=scores[label] < self.min_confidence,
                ))
        return decisions


class HybridRouter(TranscriptRouter):
    """Cue-phrase rules for the classes they are good at, the model for the rest.

    Measured on the 146 hand-labelled sentences, the two approaches fail in
    opposite directions:

        class        rules F1   model F1
        off_topic      0.73       0.00
        exam_hint      0.50       0.00
        derivation     0.57       0.79
        definition     0.63       0.67
        example        0.60       0.56
        explanation    0.59       0.60

    The model never once predicted off-topic or exam hint. Those classes have
    7 and 3 examples in the whole corpus, far too few to learn, and they are
    exactly the two the brief requires the pipeline to act on - off-topic is
    filtered out of the notes, exam hints are highlighted. A router that scores
    0.00 on both fails the phase whatever its accuracy.

    They are also the two classes a rule is *best* at: a sponsor read is
    signalled by "subscribe", an exam hint by "remember this", and no amount of
    context changes that. So the rules keep them, with off-topic taking
    precedence over exam hint where both fire, and the model handles the
    classes that need generalisation rather than cue spotting.

    Not a fallback or an ensemble average: each class is decided by whichever
    method measurably wins on it, and the split is recorded in `meta` so any
    label can be traced to the thing that produced it.
    """

    name = "hybrid"

    def __init__(
        self,
        model: TranscriptRouter,
        rule_labels: tuple[str, ...] = ("off_topic", "exam_hint"),
        min_agreement: float = 0.5,
        min_confidence: float = 0.4,
    ):
        super().__init__(labels=model.labels, min_confidence=min_confidence)
        self.model = model
        self.rule_labels = tuple(rule_labels)
        self.min_agreement = min_agreement

    def _rule_decision(self, text: str) -> DiscourseDecision | None:
        from lecturelens.nlp.weak_labels import weak_label

        label, agreement, rules = weak_label(text)
        if label not in self.rule_labels or agreement < self.min_agreement:
            return None
        return DiscourseDecision(
            label=label,
            confidence=float(agreement),
            scores={label: round(float(agreement), 4)},
            router=f"{self.name}:rule",
            ambiguous=False,
        )

    def predict(self, text: str) -> DiscourseDecision:
        return self._rule_decision(text) or self.model.predict(text)

    def predict_scores(self, text: str) -> dict[str, float]:
        decision = self._rule_decision(text)
        return decision.scores if decision else self.model.predict_scores(text)

    def predict_batch(self, texts: list[str]) -> list[DiscourseDecision]:
        """Batch through the model once, then let rules override where they fire."""
        decisions = list(self.model.predict_batch(texts))
        for i, text in enumerate(texts):
            rule = self._rule_decision(text)
            if rule is not None:
                decisions[i] = rule
        return decisions


def build_transcript_router(config, device: str = "cpu") -> TranscriptRouter:
    """Construct whichever version the config asks for, falling back safely."""
    version = config.get("transcript_router.version", "tfidf_logreg")
    labels = tuple(config.get("transcript_router.labels", LABELS))
    min_confidence = config.get("transcript_router.min_confidence", 0.4)

    if version == "distilbert":
        try:
            router = DistilBertRouter(
                model_dir=config.get("transcript_router.distilbert_dir",
                                     "models/transcript_router_distilbert"),
                base_model=config.get("transcript_router.distilbert_model"),
                labels=labels, min_confidence=min_confidence, device=device,
            )
            router._load()
            return router
        except FileNotFoundError as exc:
            log.warning("%s; falling back to the TF-IDF baseline", exc)

    checkpoint = Path(config.get("transcript_router.checkpoint",
                                 "models/transcript_router.joblib"))
    if checkpoint.exists():
        model = TfidfLogRegRouter.load(checkpoint, min_confidence=min_confidence)
        if config.get("transcript_router.hybrid_rules", True):
            return HybridRouter(
                model,
                rule_labels=tuple(config.get(
                    "transcript_router.rule_labels", ("off_topic", "exam_hint"))),
                min_confidence=min_confidence,
            )
        return model
    raise FileNotFoundError(
        f"no transcript-router checkpoint at {checkpoint}; train one with "
        "scripts/train_transcript_router.py"
    )
