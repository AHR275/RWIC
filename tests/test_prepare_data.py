from pathlib import Path

import pytest

from scripts.prepare_data import collect_images, stratified_split, write_manifests


def make_class_folders(root: Path, images_per_class: int = 10) -> None:
    for label in ("plastic", "paper", "metal"):
        folder = root / label
        folder.mkdir(parents=True)
        for index in range(images_per_class):
            (folder / f"image-{index}.jpg").touch()


def test_collect_images_finds_supported_files_and_ignores_other_files(tmp_path: Path) -> None:
    make_class_folders(tmp_path)
    (tmp_path / "plastic" / "notes.txt").touch()

    rows = collect_images(tmp_path)

    assert len(rows) == 30
    assert {label for _, label in rows} == {"plastic", "paper", "metal"}


def test_collect_images_reports_missing_class_folder(tmp_path: Path) -> None:
    (tmp_path / "plastic").mkdir()

    with pytest.raises(ValueError, match="Missing class folders"):
        collect_images(tmp_path)


def test_split_is_stratified_deterministic_and_disjoint(tmp_path: Path) -> None:
    make_class_folders(tmp_path)
    rows = collect_images(tmp_path)

    first = stratified_split(rows, seed=42, train_fraction=0.7, validation_fraction=0.15)
    second = stratified_split(rows, seed=42, train_fraction=0.7, validation_fraction=0.15)

    assert first == second
    assert [len(first[name]) for name in ("train", "validation", "test")] == [21, 3, 6]
    paths = [path for split in first.values() for path, _ in split]
    assert len(paths) == len(set(paths))


def test_split_requires_enough_examples_for_each_class(tmp_path: Path) -> None:
    make_class_folders(tmp_path, images_per_class=2)

    with pytest.raises(ValueError, match="at least 3 images"):
        stratified_split(collect_images(tmp_path), seed=42, train_fraction=0.7, validation_fraction=0.15)


def test_manifests_include_header_and_labels(tmp_path: Path) -> None:
    make_class_folders(tmp_path)
    splits = stratified_split(collect_images(tmp_path), seed=42, train_fraction=0.7, validation_fraction=0.15)

    write_manifests(splits, tmp_path / "manifests")

    assert (tmp_path / "manifests" / "train.csv").read_text(encoding="utf-8").startswith("path,label\n")
