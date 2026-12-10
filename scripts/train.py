"""Train and evaluate a MobileNetV3 transfer-learning baseline with Hydra config."""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Any

import hydra
import torch
from omegaconf import DictConfig, OmegaConf
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from app.inference import CLASSES


class ManifestDataset(Dataset):
    """Read image paths and labels from a Stage 2 CSV manifest."""

    def __init__(self, manifest: Path, project_root: Path, transform: transforms.Compose) -> None:
        self.transform = transform
        self.class_to_index = {name: index for index, name in enumerate(CLASSES)}
        with manifest.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None or not {"path", "label"}.issubset(reader.fieldnames):
                raise ValueError(f"Manifest must have 'path' and 'label' columns: {manifest}")
            self.rows = []
            for row in reader:
                label = row["label"]
                if label not in self.class_to_index:
                    raise ValueError(f"Unsupported label '{label}' in {manifest}")
                path = Path(row["path"])
                if not path.is_absolute():
                    path = project_root / path
                self.rows.append((path, self.class_to_index[label]))
        if not self.rows:
            raise ValueError(f"Manifest contains no image rows: {manifest}")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        path, label = self.rows[index]
        with Image.open(path) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, label


def build_transforms(image_size: int) -> tuple[transforms.Compose, transforms.Compose]:
    """Return training and evaluation transforms with ImageNet normalization."""
    weights_transform = MobileNet_V3_Small_Weights.DEFAULT.transforms()
    mean = weights_transform.mean
    std = weights_transform.std
    normalize = transforms.Normalize(mean=mean, std=std)
    training = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.RandomCrop(image_size),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
        ]
    )
    evaluation = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            normalize,
        ]
    )
    return training, evaluation


def make_model(class_count: int, pretrained: bool) -> nn.Module:
    """Create MobileNetV3 Small and replace its output layer."""
    weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    model = mobilenet_v3_small(weights=weights)
    for parameter in model.parameters():
        parameter.requires_grad = False
    final_layer = model.classifier[3]
    model.classifier[3] = nn.Linear(final_layer.in_features, class_count)
    return model


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    loss_function: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, float]:
    """Run one training or evaluation epoch and return average loss and accuracy."""
    training = optimizer is not None
    model.train(training)
    if training:
        model.features.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = loss_function(logits, labels)
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += batch_size
    return {"loss": total_loss / total, "accuracy": correct / total}


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    loss_function: nn.Module,
    device: torch.device,
) -> dict[str, Any]:
    """Compute test accuracy, per-class precision/recall/F1, and confusion matrix."""
    model.eval()
    total_loss = 0.0
    total = 0
    correct = 0
    confusion = [[0 for _ in CLASSES] for _ in CLASSES]
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            loss = loss_function(logits, labels)
            predictions = logits.argmax(dim=1)
            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total += batch_size
            correct += (predictions == labels).sum().item()
            for actual, predicted in zip(labels.cpu().tolist(), predictions.cpu().tolist()):
                confusion[actual][predicted] += 1

    per_class = {}
    for index, name in enumerate(CLASSES):
        true_positive = confusion[index][index]
        support = sum(confusion[index])
        predicted_count = sum(row[index] for row in confusion)
        precision = true_positive / predicted_count if predicted_count else 0.0
        recall = true_positive / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
    return {
        "loss": total_loss / total,
        "accuracy": correct / total,
        "per_class": per_class,
        "confusion_matrix": {name: row for name, row in zip(CLASSES, confusion)},
        "class_order": list(CLASSES),
        "sample_count": total,
    }


@hydra.main(version_base="1.3", config_path="../configs", config_name="train")
def main(config: DictConfig) -> None:
    """Train, select the best checkpoint on validation accuracy, and evaluate once on test."""
    configured_classes = tuple(config.classes)
    if configured_classes != CLASSES:
        raise ValueError(f"Configured classes must match the inference class order: {CLASSES}")

    seed = int(config.seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    project_root = Path.cwd().resolve()

    train_transform, evaluation_transform = build_transforms(int(config.data.image_size))
    datasets = {
        "train": ManifestDataset(
            project_root / config.data.train_manifest, project_root, train_transform
        ),
        "validation": ManifestDataset(
            project_root / config.data.validation_manifest, project_root, evaluation_transform
        ),
        "test": ManifestDataset(
            project_root / config.data.test_manifest, project_root, evaluation_transform
        ),
    }
    loaders = {
        name: DataLoader(
            dataset,
            batch_size=int(config.data.batch_size),
            shuffle=name == "train",
            num_workers=int(config.data.num_workers),
            pin_memory=device.type == "cuda",
        )
        for name, dataset in datasets.items()
    }

    if config.model.architecture != "mobilenet_v3_small":
        raise ValueError(
            "This baseline currently supports model.architecture=mobilenet_v3_small only."
        )
    pretrained = str(config.model.weights).upper() == "DEFAULT"
    model = make_model(len(CLASSES), pretrained).to(device)
    loss_function = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=float(config.model.learning_rate),
        weight_decay=float(config.model.weight_decay),
    )

    checkpoint_path = project_root / config.paths.checkpoint
    output_dir = project_root / config.paths.output_dir
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    history = []
    best_validation_accuracy = -1.0
    normalization = {
        "mean": list(MobileNet_V3_Small_Weights.DEFAULT.transforms().mean),
        "std": list(MobileNet_V3_Small_Weights.DEFAULT.transforms().std),
    }
    class_counts = {
        split: {
            label: sum(1 for _, index in dataset.rows if CLASSES[index] == label)
            for label in CLASSES
        }
        for split, dataset in datasets.items()
    }

    print(f"Training on {device}; class counts: {class_counts}")
    for epoch in range(1, int(config.training.epochs) + 1):
        train_metrics = run_epoch(model, loaders["train"], loss_function, device, optimizer)
        validation_metrics = run_epoch(model, loaders["validation"], loss_function, device)
        record = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "validation_loss": validation_metrics["loss"],
            "validation_accuracy": validation_metrics["accuracy"],
        }
        history.append(record)
        print(
            f"epoch {epoch}/{config.training.epochs} "
            f"train_loss={record['train_loss']:.4f} train_acc={record['train_accuracy']:.3f} "
            f"val_loss={record['validation_loss']:.4f} val_acc={record['validation_accuracy']:.3f}"
        )
        if validation_metrics["accuracy"] > best_validation_accuracy:
            best_validation_accuracy = validation_metrics["accuracy"]
            torch.save(
                {
                    "architecture": str(config.model.architecture),
                    "classes": list(CLASSES),
                    "image_size": int(config.data.image_size),
                    "normalization": normalization,
                    "model_state_dict": model.state_dict(),
                    "selected_epoch": epoch,
                    "config": OmegaConf.to_container(config, resolve=True),
                },
                checkpoint_path,
            )

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_metrics = evaluate(model, loaders["test"], loss_function, device)
    results = {
        "model": str(config.model.architecture),
        "selected_epoch": checkpoint["selected_epoch"],
        "device": str(device),
        "seed": seed,
        "train_samples": len(datasets["train"]),
        "validation_samples": len(datasets["validation"]),
        "class_counts": class_counts,
        "config": OmegaConf.to_container(config, resolve=True),
        "test": test_metrics,
    }
    (output_dir / "training_history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    (output_dir / "test_metrics.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    print(f"Best checkpoint: {checkpoint_path}")
    print(f"Test accuracy: {test_metrics['accuracy']:.3f}")
    print(f"Test metrics: {output_dir / 'test_metrics.json'}")


if __name__ == "__main__":
    main()
