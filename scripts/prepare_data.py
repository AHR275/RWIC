"""Inspect a class-folder image dataset and write deterministic split manifests."""

from __future__ import annotations

import argparse
import csv
import random
from collections import Counter
from pathlib import Path

CLASSES = ("plastic", "paper", "metal")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def collect_images(root: Path) -> list[tuple[Path, str]]:
    """Collect supported image paths from `root/<class>/<image>` folders."""
    rows: list[tuple[Path, str]] = []
    missing = [name for name in CLASSES if not (root / name).is_dir()]
    if missing:
        raise ValueError(f"Missing class folders under {root}: {', '.join(missing)}")
    for label in CLASSES:
        rows.extend(
            (path, label)
            for path in sorted((root / label).rglob("*"))
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
    counts = Counter(label for _, label in rows)
    empty = [label for label in CLASSES if not counts[label]]
    if empty:
        raise ValueError(f"No supported images found for: {', '.join(empty)}")
    return rows


def stratified_split(
    rows: list[tuple[Path, str]], seed: int, train_fraction: float, validation_fraction: float
) -> dict[str, list[tuple[Path, str]]]:
    """Split each class independently to preserve class proportions."""
    if not 0 < train_fraction < 1 or not 0 < validation_fraction < 1:
        raise ValueError("Train and validation fractions must be between 0 and 1.")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("Train and validation fractions must sum to less than 1.")
    rng = random.Random(seed)
    splits: dict[str, list[tuple[Path, str]]] = {"train": [], "validation": [], "test": []}
    for label in CLASSES:
        items = [row for row in rows if row[1] == label]
        if len(items) < 3:
            raise ValueError(f"Class '{label}' needs at least 3 images to populate all splits.")
        rng.shuffle(items)
        train_end = max(1, int(len(items) * train_fraction))
        validation_end = max(train_end + 1, int(len(items) * (train_fraction + validation_fraction)))
        validation_end = min(validation_end, len(items) - 1)
        splits["train"].extend(items[:train_end])
        splits["validation"].extend(items[train_end:validation_end])
        splits["test"].extend(items[validation_end:])
    for items in splits.values():
        rng.shuffle(items)
    return splits


def write_manifests(splits: dict[str, list[tuple[Path, str]]], output: Path) -> None:
    """Write CSV manifests with paths relative to the current process directory."""
    output.mkdir(parents=True, exist_ok=True)
    for split, rows in splits.items():
        with (output / f"{split}.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(("path", "label"))
            writer.writerows((path.as_posix(), label) for path, label in rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"), help="Class-folder dataset root")
    parser.add_argument("--output-dir", type=Path, default=Path("data/splits"), help="Manifest output folder")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-fraction", type=float, default=0.70)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    args = parser.parse_args()

    rows = collect_images(args.data_dir)
    splits = stratified_split(rows, args.seed, args.train_fraction, args.validation_fraction)
    write_manifests(splits, args.output_dir)
    print(f"Found {len(rows)} images. Wrote split manifests to {args.output_dir}.")
    for split, items in splits.items():
        counts = Counter(label for _, label in items)
        print(f"{split}: {len(items)} images ({', '.join(f'{label}={counts[label]}' for label in CLASSES)})")


if __name__ == "__main__":
    main()
