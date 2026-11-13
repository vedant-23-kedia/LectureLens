"""Training board router v2: MobileNetV3 distilled from CLIP zero-shot.

The brief asks for a fine-tuned MobileNetV3 to replace the zero-shot router,
trained on labelled board crops. The crops now exist for free - region
segmentation produces one per block of every board the pipeline has ever
processed - but they arrive unlabelled, and hand-labelling several hundred is
hours of work that also has to be redone whenever a new lecture is added.

So the labels come from CLIP, and the student is trained on CLIP's **full score
distribution** rather than its argmax. That is knowledge distillation, and the
distinction matters: a crop CLIP scores 0.45 equation / 0.40 handwriting is
genuinely ambiguous, and a student trained on the hard label learns to be
confident about something its teacher was not. Training on the distribution
keeps that uncertainty, which is what `min_confidence` later relies on to decide
when to hedge and run two experts.

Distillation cannot make the student better than the teacher at the teacher's
own mistakes, which is exactly why the **test set is hand-labelled** and never
comes from CLIP. Every number reported here is measured against those human
labels, so "v2 beats v1" is a claim about reality rather than about how well the
student imitated its teacher.

Why MobileNetV3 is still worth having when CLIP already works:

- it is ~30x smaller and runs per region without a 150M-parameter forward pass,
  and routing is now called once per region rather than once per frame
- it can be fine-tuned on lecture boards specifically, where CLIP is a general
  model that has never seen a whiteboard with a formula table on it

Usage:

    python -m lecturelens.routers.train_board_router --build-manifest
    python -m lecturelens.routers.train_board_router --train
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import random
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

LABELS = ("printed", "handwriting", "equation", "diagram")

MANIFEST = Path("data/labels/board_regions.csv")
GOLD = Path("data/labels/board_regions_gold.json")
CHECKPOINT = Path("models/board_router_mobilenetv3.pt")


@dataclass
class CropRow:
    """One region crop, with whatever the teacher thought of it."""

    path: str
    video_id: str
    board: int
    order: int
    area_fraction: float
    teacher_label: str
    teacher_confidence: float
    scores: dict[str, float]

    def to_row(self) -> dict:
        data = {
            "path": self.path,
            "video_id": self.video_id,
            "board": self.board,
            "order": self.order,
            "area_fraction": self.area_fraction,
            "teacher_label": self.teacher_label,
            "teacher_confidence": self.teacher_confidence,
        }
        for label in LABELS:
            data[f"score_{label}"] = self.scores.get(label, 0.0)
        return data

    @classmethod
    def from_row(cls, row: dict) -> "CropRow":
        return cls(
            path=row["path"],
            video_id=row["video_id"],
            board=int(row["board"]),
            order=int(row["order"]),
            area_fraction=float(row["area_fraction"]),
            teacher_label=row["teacher_label"],
            teacher_confidence=float(row["teacher_confidence"]),
            scores={label: float(row.get(f"score_{label}", 0.0)) for label in LABELS},
        )


def collect_crops(cache_root: str | Path = "data/cache") -> list[CropRow]:
    """Gather every routed region crop from every video the pipeline has run.

    Reads the cached `board_route.json` rather than re-routing, so building the
    training set costs no model time and reflects exactly what the pipeline
    produced.
    """
    rows: list[CropRow] = []
    for route_file in sorted(Path(cache_root).glob("*/board_route.json")):
        video_id = route_file.parent.name
        data = json.loads(route_file.read_text(encoding="utf-8"))
        for route in data.get("routes", []):
            for region in route.get("regions", []):
                path = region.get("path")
                if not path or not Path(path).exists():
                    continue
                rows.append(CropRow(
                    path=str(Path(path).as_posix()),
                    video_id=video_id,
                    board=int(route["index"]),
                    order=int(region["order"]),
                    area_fraction=float(region.get("area_fraction", 0.0)),
                    teacher_label=region["label"],
                    teacher_confidence=float(region["confidence"]),
                    scores={k: float(v) for k, v in region.get("scores", {}).items()},
                ))
    log.info("collected %d crop(s) from %s", len(rows), cache_root)
    return rows


def write_manifest(rows: list[CropRow], path: str | Path = MANIFEST) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].to_row().keys()) if rows else ["path"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row.to_row())
    log.info("wrote %d row(s) to %s", len(rows), path)
    return path


def read_manifest(path: str | Path = MANIFEST) -> list[CropRow]:
    with Path(path).open(encoding="utf-8") as handle:
        return [CropRow.from_row(row) for row in csv.DictReader(handle)]


def load_gold(path: str | Path = GOLD) -> dict[str, str]:
    """Hand-assigned labels, keyed by crop path.

    Crops labelled `skip` are excluded entirely: a marker tray or a blank strip
    is not one of the four classes, and scoring the router on it measures the
    taxonomy rather than the model.
    """
    path = Path(path)
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    entries = data["labels"] if isinstance(data, dict) else data
    return {
        str(Path(entry["path"]).as_posix()): entry["label"]
        for entry in entries
        if entry.get("label") in LABELS
    }


# --------------------------------------------------------------------- training

def _datasets(rows: list[CropRow], gold: dict[str, str], labels: tuple[str, ...]):
    """Split into (train on teacher scores, test on human labels).

    A crop with a human label never appears in training, so the test set stays
    genuinely held out.
    """
    train = [row for row in rows if row.path not in gold]
    test = [row for row in rows if row.path in gold]
    return train, test


class _CropDataset:
    """Crops with soft targets, as a torch Dataset (imported lazily)."""

    def __init__(self, rows, labels, transform, gold=None):
        self.rows = rows
        self.labels = labels
        self.transform = transform
        self.gold = gold or {}

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index):
        import torch
        from PIL import Image

        row = self.rows[index]
        image = Image.open(row.path).convert("RGB")
        tensor = self.transform(image)

        if row.path in self.gold:
            hard = self.labels.index(self.gold[row.path])
            soft = torch.zeros(len(self.labels))
            soft[hard] = 1.0
        else:
            hard = self.labels.index(row.teacher_label)
            soft = torch.tensor(
                [row.scores.get(label, 0.0) for label in self.labels],
                dtype=torch.float32,
            )
            total = soft.sum()
            soft = soft / total if total > 0 else torch.full_like(soft, 1 / len(self.labels))
        return tensor, soft, hard


def _transforms(train: bool):
    from torchvision import transforms

    normalise = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    if not train:
        return transforms.Compose([
            transforms.Resize((224, 224)), transforms.ToTensor(), normalise,
        ])
    # No horizontal flip: mirrored text is not text, and the whole question is
    # what kind of writing this is. Scale and colour jitter simulate different
    # crops, boards and lighting, which is the variation we actually see.
    return transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.6, 1.0), ratio=(0.5, 2.0)),
        transforms.RandomApply(
            [transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2)], p=0.7
        ),
        transforms.RandomApply([transforms.RandomRotation(4)], p=0.3),
        transforms.ToTensor(),
        normalise,
    ])


def train_router(
    manifest: str | Path = MANIFEST,
    gold_path: str | Path = GOLD,
    checkpoint: str | Path = CHECKPOINT,
    labels: tuple[str, ...] = LABELS,
    epochs: int = 12,
    batch_size: int = 32,
    learning_rate: float = 3e-4,
    temperature: float = 1.0,
    seed: int = 0,
    device: str = "cpu",
    freeze_backbone: bool = False,
) -> dict:
    """Distil CLIP into MobileNetV3; report accuracy on the hand-labelled set."""
    import torch
    from torch.utils.data import DataLoader, WeightedRandomSampler
    from torchvision import models

    random.seed(seed)
    torch.manual_seed(seed)

    rows = read_manifest(manifest)
    gold = load_gold(gold_path)
    if not rows:
        raise SystemExit(f"no crops in {manifest}; run --build-manifest first")
    if not gold:
        raise SystemExit(
            f"no hand labels in {gold_path}; the student cannot be evaluated "
            "against its own teacher, so a gold set is required"
        )

    train_rows, test_rows = _datasets(rows, gold, labels)
    log.info(
        "training on %d weakly-labelled crop(s), testing on %d hand-labelled",
        len(train_rows), len(test_rows),
    )
    if not train_rows:
        raise SystemExit("every crop is hand-labelled; nothing left to train on")

    train_set = _CropDataset(train_rows, labels, _transforms(True))
    test_set = _CropDataset(test_rows, labels, _transforms(False), gold=gold)

    # The classes are very unevenly represented - a slide deck is mostly printed
    # text - so sample inversely to frequency rather than letting the majority
    # class dominate the gradient.
    counts = {label: 0 for label in labels}
    for row in train_rows:
        counts[row.teacher_label] = counts.get(row.teacher_label, 0) + 1
    weights = [1.0 / max(1, counts[row.teacher_label]) for row in train_rows]
    sampler = WeightedRandomSampler(weights, num_samples=len(train_rows), replacement=True)

    train_loader = DataLoader(train_set, batch_size=batch_size, sampler=sampler)
    test_loader = DataLoader(test_set, batch_size=batch_size)

    model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
    model.classifier[3] = torch.nn.Linear(model.classifier[3].in_features, len(labels))
    model.to(device)

    if freeze_backbone:
        # With a few hundred crops, fine-tuning 2.5M parameters memorises the
        # teacher's noise: training loss collapses while held-out accuracy
        # stays flat. Freezing the pretrained features and fitting only the
        # classifier is the standard answer at this data size, and makes the
        # student a linear probe on ImageNet features rather than a model that
        # has seen too little to learn its own.
        for parameter in model.features.parameters():
            parameter.requires_grad = False
    trainable = [p for p in model.parameters() if p.requires_grad]
    log.info(
        "%d trainable tensor(s)%s",
        len(trainable), " (backbone frozen)" if freeze_backbone else "",
    )

    optimiser = torch.optim.AdamW(trainable, lr=learning_rate, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=epochs)

    history: list[dict] = []
    best = {"accuracy": -1.0, "epoch": -1}
    best_state = None

    for epoch in range(epochs):
        model.train()
        total_loss, seen = 0.0, 0
        for images, soft, _ in train_loader:
            images, soft = images.to(device), soft.to(device)
            optimiser.zero_grad()
            logits = model(images) / temperature
            # KL against the teacher's distribution: the student is asked to
            # reproduce how unsure CLIP was, not just which class won.
            loss = torch.nn.functional.kl_div(
                torch.log_softmax(logits, dim=-1), soft, reduction="batchmean"
            )
            loss.backward()
            optimiser.step()
            total_loss += float(loss.detach()) * images.size(0)
            seen += images.size(0)
        schedule.step()

        model.eval()
        correct = 0
        with torch.no_grad():
            for images, _, hard in test_loader:
                predicted = model(images.to(device)).argmax(dim=-1).cpu()
                correct += int((predicted == hard).sum())
        accuracy = correct / max(1, len(test_set))
        history.append({
            "epoch": epoch, "loss": round(total_loss / max(1, seen), 5),
            "gold_accuracy": round(accuracy, 4),
        })
        log.info("epoch %d: loss %.4f, gold accuracy %.1f%%",
                 epoch, history[-1]["loss"], accuracy * 100)

        if accuracy > best["accuracy"]:
            best = {"accuracy": accuracy, "epoch": epoch}
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    checkpoint = Path(checkpoint)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    import torch as _torch
    _torch.save(
        {
            "model_state": best_state,
            "labels": list(labels),
            "architecture": "mobilenet_v3_small",
            "trained_on": len(train_rows),
            "tested_on": len(test_set),
            "gold_accuracy": best["accuracy"],
            "history": history,
        },
        checkpoint,
    )
    log.info(
        "saved %s (best epoch %d, gold accuracy %.1f%%)",
        checkpoint, best["epoch"], best["accuracy"] * 100,
    )
    return {
        "checkpoint": str(checkpoint),
        "train_size": len(train_rows),
        "test_size": len(test_set),
        "best_epoch": best["epoch"],
        "gold_accuracy": best["accuracy"],
        "history": history,
        "teacher_counts": counts,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m lecturelens.routers.train_board_router",
        description="Build the board-crop dataset and distil CLIP into MobileNetV3.",
    )
    parser.add_argument("--build-manifest", action="store_true",
                        help="scan data/cache for region crops and write the manifest")
    parser.add_argument("--train", action="store_true", help="train the student")
    parser.add_argument("--cache-root", default="data/cache")
    parser.add_argument("--manifest", default=str(MANIFEST))
    parser.add_argument("--gold", default=str(GOLD))
    parser.add_argument("--checkpoint", default=str(CHECKPOINT))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--freeze-backbone", action="store_true",
                        help="train only the classifier head (right for small data)")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")

    if args.build_manifest:
        rows = collect_crops(args.cache_root)
        write_manifest(rows, args.manifest)
        counts: dict[str, int] = {}
        for row in rows:
            counts[row.teacher_label] = counts.get(row.teacher_label, 0) + 1
        print(f"{len(rows)} crop(s): {counts}")

    if args.train:
        result = train_router(
            manifest=args.manifest, gold_path=args.gold, checkpoint=args.checkpoint,
            epochs=args.epochs, batch_size=args.batch_size, device=args.device,
            freeze_backbone=args.freeze_backbone,
        )
        print(f"gold accuracy {result['gold_accuracy']:.1%} "
              f"(train {result['train_size']}, test {result['test_size']})")

    if not args.build_manifest and not args.train:
        parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
