from pathlib import Path

import pytest
from PIL import Image

from scripts.prepare_data import collect_images, inspect_image, stratified_split, write_manifests


def make_class_folders(root: Path, images_per_class: int = 10) -> None:
    for label in ("plastic", "paper", "metal", "glass"):
        folder = root / label
        folder.mkdir(parents=True)
        for index in range(images_per_class):
            Image.new("RGB", (10, 10), color="white").save(folder / f"image-{index}.jpg")


def test_collect_images_finds_supported_files_and_ignores_other_files(tmp_path: Path) -> None:
    make_class_folders(tmp_path)
    (tmp_path / "plastic" / "notes.txt").touch()

    rows, warnings = collect_images(tmp_path)

    assert len(rows) == 40
    assert warnings == []
    assert {label for _, label in rows} == {"plastic", "paper", "metal", "glass"}


def test_collect_images_reports_missing_class_folder(tmp_path: Path) -> None:
    (tmp_path / "plastic").mkdir()

    with pytest.raises(ValueError, match="Missing class folders"):
        collect_images(tmp_path)


def test_split_is_stratified_deterministic_and_disjoint(tmp_path: Path) -> None:
    make_class_folders(tmp_path)
    rows, _ = collect_images(tmp_path)

    first = stratified_split(rows, seed=42, train_fraction=0.7, validation_fraction=0.15)
    second = stratified_split(rows, seed=42, train_fraction=0.7, validation_fraction=0.15)

    assert first == second
    assert [len(first[name]) for name in ("train", "validation", "test")] == [28, 4, 8]
    paths = [path for split in first.values() for path, _ in split]
    assert len(paths) == len(set(paths))


def test_split_requires_enough_examples_for_each_class(tmp_path: Path) -> None:
    make_class_folders(tmp_path, images_per_class=2)

    with pytest.raises(ValueError, match="at least 3 images"):
        stratified_split(
            collect_images(tmp_path)[0],
            seed=42,
            train_fraction=0.7,
            validation_fraction=0.15,
        )


def test_manifests_include_header_and_labels(tmp_path: Path) -> None:
    make_class_folders(tmp_path)
    rows, _ = collect_images(tmp_path)
    splits = stratified_split(rows, seed=42, train_fraction=0.7, validation_fraction=0.15)

    write_manifests(splits, tmp_path / "manifests", relative_to=tmp_path)

    train_manifest = (tmp_path / "manifests" / "train.csv").read_text(encoding="utf-8")
    assert train_manifest.startswith("path,label\n")


def test_integrity_check_skips_unreadable_images(tmp_path: Path) -> None:
    make_class_folders(tmp_path)
    invalid = tmp_path / "plastic" / "broken.jpg"
    invalid.write_bytes(b"not a real image")

    rows, warnings = collect_images(tmp_path, check_integrity=True)

    assert len(rows) == 40
    assert len(warnings) == 1
    assert "broken.jpg" in warnings[0]


def test_inspect_image_returns_dimensions_for_valid_image(tmp_path: Path) -> None:
    image_path = tmp_path / "sample.png"
    Image.new("RGB", (12, 8)).save(image_path)

    valid, detail = inspect_image(image_path)

    assert valid is True
    assert detail == "12x8"


def test_split_rejects_invalid_fractions(tmp_path: Path) -> None:
    make_class_folders(tmp_path)
    rows, _ = collect_images(tmp_path)

    with pytest.raises(ValueError, match="sum to less than 1"):
        stratified_split(rows, seed=42, train_fraction=0.8, validation_fraction=0.2)


def test_each_split_has_each_class_at_minimum_supported_size(tmp_path: Path) -> None:
    make_class_folders(tmp_path, images_per_class=3)
    rows, _ = collect_images(tmp_path)

    splits = stratified_split(rows, seed=42, train_fraction=0.7, validation_fraction=0.15)

    assert all(
        {label for _, label in split} == {"plastic", "paper", "metal", "glass"}
        for split in splits.values()
    )
