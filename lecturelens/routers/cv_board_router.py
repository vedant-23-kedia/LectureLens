"""Board router v2, trained on human labels and measured by cross-validation.

Why this replaces the distillation path
---------------------------------------
`train_board_router` distils CLIP into MobileNetV3 and keeps the hand-labelled
crops as a held-out test set. That was the right design when 60 crops were
labelled and 235 were not. It is the wrong design now, for two measured
reasons.

**The teacher cannot teach one of the classes.** Against the 295 crops that now
have human labels, CLIP agrees 71.2% of the time overall and has *zero* recall
on handwriting: of 44 crops a person labelled handwriting, CLIP calls 20
printed, 23 equation and none handwriting. A student trained on CLIP's
predictions cannot learn a class its teacher never predicts, however much data
it sees. That is the honest explanation for v2 losing to v1 before.

**There is nothing left to distil on.** The split was "train on crops without a
human label, test on crops with one". With every crop now labelled, that
leaves 53 training rows - and those 53 are precisely the ones nobody could
label.

So the student is trained on the human labels directly. That makes the old
held-out split impossible - the labels are now both the training signal and
the only ground truth - so the measurement changes with it: stratified k-fold
cross-validation, where every crop is in the test fold exactly once and never
in the fold that trained the model judging it. CLIP is scored on the *same*
folds, so the comparison is like for like rather than two numbers from two
different test sets.

What the numbers mean, and do not
---------------------------------
Agreement between the two people who labelled these crops was 50.3%, kappa
0.389. A model cannot be more right than its ground truth, so accuracy here is
bounded by how well-defined the classes are, and the gap between folds matters
as much as the mean. Both are reported.

    python -m lecturelens.routers.cv_board_router --device cuda
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from lecturelens.routers.train_board_router import (
    CHECKPOINT,
    GOLD,
    LABELS,
    MANIFEST,
    _CropDataset,
    _transforms,
    load_gold,
    read_manifest,
)

log = logging.getLogger(__name__)

RESULTS = Path("evaluation/results/board_router_cv.json")


def labelled_rows(manifest=MANIFEST, gold_path=GOLD, labels=LABELS):
    """Manifest rows that carry a human label, with that label attached."""
    gold = load_gold(gold_path)
    rows, targets = [], []
    for row in read_manifest(manifest):
        label = gold.get(row.path)
        if label in labels:
            rows.append(row)
            targets.append(label)
    return rows, targets, gold


def build_model(labels, device: str, freeze_backbone: bool):
    import torch
    from torchvision import models

    model = models.mobilenet_v3_small(
        weights=models.MobileNet_V3_Small_Weights.DEFAULT)
    model.classifier[3] = torch.nn.Linear(
        model.classifier[3].in_features, len(labels))
    if freeze_backbone:
        # Around 200 crops per training fold. Fine-tuning 2.5M parameters on
        # that memorises noise; fitting only the classifier makes the student
        # a linear probe on ImageNet features, which is the standard answer at
        # this data size.
        for parameter in model.features.parameters():
            parameter.requires_grad = False
    return model.to(device)


def train_one_fold(train_rows, train_gold, labels, *, epochs, batch_size,
                   learning_rate, device, freeze_backbone, seed):
    import torch
    from torch.utils.data import DataLoader, WeightedRandomSampler

    torch.manual_seed(seed)
    dataset = _CropDataset(train_rows, labels, _transforms(True),
                           gold=train_gold)

    # A deck is mostly printed text, so sample inversely to frequency rather
    # than letting the majority class own the gradient.
    counts = {label: 0 for label in labels}
    for row in train_rows:
        counts[train_gold[row.path]] += 1
    weights = [1.0 / max(1, counts[train_gold[row.path]]) for row in train_rows]
    loader = DataLoader(
        dataset, batch_size=batch_size,
        sampler=WeightedRandomSampler(weights, len(train_rows), replacement=True),
    )

    model = build_model(labels, device, freeze_backbone)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimiser = torch.optim.AdamW(trainable, lr=learning_rate, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=epochs)
    loss_fn = torch.nn.CrossEntropyLoss()

    model.train()
    for _ in range(epochs):
        for images, _soft, hard in loader:
            images, hard = images.to(device), hard.to(device)
            optimiser.zero_grad()
            loss = loss_fn(model(images), hard)
            loss.backward()
            optimiser.step()
        schedule.step()
    return model


def predict(model, rows, gold, labels, device, batch_size=32):
    import torch
    from torch.utils.data import DataLoader

    loader = DataLoader(
        _CropDataset(rows, labels, _transforms(False), gold=gold),
        batch_size=batch_size,
    )
    model.eval()
    out = []
    with torch.no_grad():
        for images, _soft, _hard in loader:
            out.extend(model(images.to(device)).argmax(dim=-1).cpu().tolist())
    return [labels[i] for i in out]


def cross_validate(*, manifest=MANIFEST, gold_path=GOLD, labels=LABELS,
                   folds: int = 5, epochs: int = 12, batch_size: int = 32,
                   learning_rate: float = 3e-4, seed: int = 0,
                   device: str = "cpu", freeze_backbone: bool = True) -> dict:
    """Train and score the student fold by fold, and CLIP on the same folds."""
    import numpy as np
    from sklearn.metrics import classification_report, confusion_matrix
    from sklearn.model_selection import StratifiedKFold

    rows, targets, gold = labelled_rows(manifest, gold_path, labels)
    if len(rows) < folds * len(labels):
        raise SystemExit(
            f"only {len(rows)} labelled crops; too few for {folds}-fold "
            f"cross-validation across {len(labels)} classes"
        )
    log.info("%d hand-labelled crops across %d classes", len(rows), len(labels))

    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    truth: list[str] = []
    student: list[str] = []
    teacher: list[str] = []
    per_fold: list[dict] = []

    for fold, (train_idx, test_idx) in enumerate(splitter.split(rows, targets), 1):
        train_rows = [rows[i] for i in train_idx]
        test_rows = [rows[i] for i in test_idx]
        model = train_one_fold(
            train_rows, gold, labels, epochs=epochs, batch_size=batch_size,
            learning_rate=learning_rate, device=device,
            freeze_backbone=freeze_backbone, seed=seed + fold,
        )
        predicted = predict(model, test_rows, gold, labels, device, batch_size)
        actual = [gold[r.path] for r in test_rows]
        clip = [r.teacher_label for r in test_rows]

        truth.extend(actual)
        student.extend(predicted)
        teacher.extend(clip)

        hit = sum(a == b for a, b in zip(actual, predicted)) / len(actual)
        clip_hit = sum(a == b for a, b in zip(actual, clip)) / len(actual)
        per_fold.append({"fold": fold, "n": len(actual),
                         "student": round(hit, 4), "clip": round(clip_hit, 4)})
        log.info("fold %d/%d (%d crops): student %.1f%%, CLIP %.1f%%",
                 fold, folds, len(actual), hit * 100, clip_hit * 100)

    student_acc = [f["student"] for f in per_fold]
    clip_acc = [f["clip"] for f in per_fold]
    result = {
        "crops": len(rows),
        "folds": folds,
        "epochs": epochs,
        "frozen_backbone": freeze_backbone,
        "per_fold": per_fold,
        "student": {
            "accuracy_mean": round(float(np.mean(student_acc)), 4),
            "accuracy_std": round(float(np.std(student_acc)), 4),
            "report": classification_report(
                truth, student, labels=list(labels), output_dict=True,
                zero_division=0),
            "confusion": confusion_matrix(
                truth, student, labels=list(labels)).tolist(),
        },
        "clip_zero_shot": {
            "accuracy_mean": round(float(np.mean(clip_acc)), 4),
            "accuracy_std": round(float(np.std(clip_acc)), 4),
            "report": classification_report(
                truth, teacher, labels=list(labels), output_dict=True,
                zero_division=0),
            "confusion": confusion_matrix(
                truth, teacher, labels=list(labels)).tolist(),
        },
        "labels": list(labels),
    }
    return result


def report(result: dict) -> str:
    labels = result["labels"]
    lines = [
        f"Board router: {result['crops']} hand-labelled crops, "
        f"{result['folds']}-fold cross-validation",
        "",
        f"{'':14}{'MobileNetV3':>14}{'CLIP zero-shot':>16}",
        f"{'accuracy':14}"
        f"{result['student']['accuracy_mean'] * 100:>13.1f}%"
        f"{result['clip_zero_shot']['accuracy_mean'] * 100:>15.1f}%",
        f"{'(std across folds)':14}"
        f"{result['student']['accuracy_std'] * 100:>13.1f} "
        f"{result['clip_zero_shot']['accuracy_std'] * 100:>14.1f}",
        "",
        "per-class F1:",
        f"{'':14}{'MobileNetV3':>14}{'CLIP zero-shot':>16}{'support':>10}",
    ]
    for label in labels:
        s = result["student"]["report"].get(label, {})
        c = result["clip_zero_shot"]["report"].get(label, {})
        lines.append(
            f"{label:14}{s.get('f1-score', 0) * 100:>13.1f}%"
            f"{c.get('f1-score', 0) * 100:>15.1f}%"
            f"{int(s.get('support', 0)):>10}"
        )
    lines += ["", "per fold:"]
    for fold in result["per_fold"]:
        lines.append(f"  fold {fold['fold']} (n={fold['n']:3d}): "
                     f"student {fold['student'] * 100:5.1f}%   "
                     f"CLIP {fold['clip'] * 100:5.1f}%")
    return "\n".join(lines)


def fit_final(*, manifest=MANIFEST, gold_path=GOLD, labels=LABELS,
              checkpoint=CHECKPOINT, epochs: int = 15, batch_size: int = 32,
              learning_rate: float = 3e-4, seed: int = 0, device: str = "cpu",
              freeze_backbone: bool = False, measured: dict | None = None) -> dict:
    """Train on every labelled crop and save the checkpoint the pipeline loads.

    Cross-validation measures; it does not leave a model behind - each fold's
    model is thrown away, and none of them has seen all the data. So the
    deployable model is fitted once more on everything, with the settings the
    cross-validation scored.

    Its accuracy is therefore **not** measured here and deliberately not
    written into the checkpoint as if it were: the only honest number for this
    model is the cross-validated one, which is carried along under
    `cv_accuracy` so the two can never be mistaken for each other.
    """
    import torch

    rows, _targets, gold = labelled_rows(manifest, gold_path, labels)
    log.info("fitting the final model on all %d labelled crops", len(rows))
    model = train_one_fold(
        rows, gold, labels, epochs=epochs, batch_size=batch_size,
        learning_rate=learning_rate, device=device,
        freeze_backbone=freeze_backbone, seed=seed,
    )

    checkpoint = Path(checkpoint)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": {k: v.detach().cpu().clone()
                            for k, v in model.state_dict().items()},
            "labels": list(labels),
            "architecture": "mobilenet_v3_small",
            "trained_on": len(rows),
            "supervision": "human labels (not distilled from CLIP)",
            "frozen_backbone": freeze_backbone,
            "epochs": epochs,
            "cv_accuracy": (measured or {}).get("student", {}).get("accuracy_mean"),
            "cv_folds": (measured or {}).get("folds"),
        },
        checkpoint,
    )
    log.info("saved %s", checkpoint)
    return {"checkpoint": str(checkpoint), "trained_on": len(rows)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", default=str(MANIFEST))
    parser.add_argument("--gold", default=str(GOLD))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--unfreeze", action="store_true",
                        help="fine-tune the whole backbone instead of a linear probe")
    parser.add_argument("--out", default=str(RESULTS))
    parser.add_argument("--save", action="store_true",
                        help="after measuring, fit on all crops and save the "
                             "checkpoint the pipeline loads")
    parser.add_argument("--checkpoint", default=str(CHECKPOINT))
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(message)s",
                        datefmt="%H:%M:%S")

    result = cross_validate(
        manifest=args.manifest, gold_path=args.gold, folds=args.folds,
        epochs=args.epochs, batch_size=args.batch_size, device=args.device,
        freeze_backbone=not args.unfreeze,
    )
    text = report(result)
    print("\n" + text + "\n")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    out.with_suffix(".txt").write_text(text + "\n", encoding="utf-8")
    print(f"written to {out} and {out.with_suffix('.txt')}")

    if args.save:
        fit_final(
            manifest=args.manifest, gold_path=args.gold,
            checkpoint=args.checkpoint, epochs=args.epochs,
            batch_size=args.batch_size, device=args.device,
            freeze_backbone=not args.unfreeze, measured=result,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
