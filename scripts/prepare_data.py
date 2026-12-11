"""Inspect a class-folder image dataset and write deterministic split manifests."""

from __future__ import annotations

import argparse
import csv
import random
from collections import Counter
from pathlib import Path

from PIL import Image, UnidentifiedImageError

CLASSES = ("plastic", "paper", "metal", "glass")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def inspect_image(path: Path) -> tuple[bool, str]:
    """Check image readability and return its dimensions or a problem description."""
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            width, height = image.size
        if width < 1 or height < 1:
            return False, "image has an empty dimension"
        return True, f"{width}x{height}"
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return False, str(exc) or "image could not be decoded"


def collect_images(
    root: Path, check_integrity: bool = False
) -> tuple[list[tuple[Path, str]], list[str]]:
    """Collect supported image paths from `root/<class>/<image>` folders.

    When `check_integrity` is true, unreadable images are skipped and returned as warnings.
    """
    rows: list[tuple[Path, str]] = []
    warnings: list[str] = []
    missing = [name for name in CLASSES if not (root / name).is_dir()]
    if missing:
        raise ValueError(f"Missing class folders under {root}: {', '.join(missing)}")
    for label in CLASSES:
        for path in sorted((root / label).rglob("*")):
            if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            if check_integrity:
                valid, detail = inspect_image(path)
                if not valid:
                    warnings.append(f"Skipped unreadable image {path}: {detail}")
                    continue
            rows.append((path, label))
    counts = Counter(label for _, label in rows)
    empty = [label for label in CLASSES if not counts[label]]
    if empty:
        raise ValueError(f"No supported images found for: {', '.join(empty)}")
    return rows, warnings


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
        train_end = min(max(1, int(len(items) * train_fraction)), len(items) - 2)
        validation_end = max(
            train_end + 1, int(len(items) * (train_fraction + validation_fraction))
        )
        validation_end = min(validation_end, len(items) - 1)
        splits["train"].extend(items[:train_end])
        splits["validation"].extend(items[train_end:validation_end])
        splits["test"].extend(items[validation_end:])
    for items in splits.values():
        rng.shuffle(items)
    return splits


def write_manifests(
    splits: dict[str, list[tuple[Path, str]]], output: Path, relative_to: Path
) -> None:
    """Write CSV manifests with portable paths relative to `relative_to`."""
    output.mkdir(parents=True, exist_ok=True)
    root = relative_to.resolve()
    for split, rows in splits.items():
        with (output / f"{split}.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(("path", "label"))
            writer.writerows(
                (path.resolve().relative_to(root).as_posix(), label) for path, label in rows
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", type=Path, default=Path("data/raw"), help="Class-folder dataset root"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/splits"), help="Manifest output folder"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-fraction", type=float, default=0.70)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument(
        "--check-integrity", action="store_true", help="Decode each image and skip unreadable files"
    )
    args = parser.parse_args()

    try:
        rows, warnings = collect_images(args.data_dir, check_integrity=args.check_integrity)
        splits = stratified_split(rows, args.seed, args.train_fraction, args.validation_fraction)
        write_manifests(splits, args.output_dir, relative_to=Path.cwd())
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Found {len(rows)} images. Wrote split manifests to {args.output_dir}.")
    for warning in warnings:
        print(f"WARNING: {warning}")
    for split, items in splits.items():
        counts = Counter(label for _, label in items)
        class_summary = ", ".join(f"{label}={counts[label]}" for label in CLASSES)
        print(f"{split}: {len(items)} images ({class_summary})")


if __name__ == "__main__":
    main()
