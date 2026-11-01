from pathlib import Path

import pytest
import yaml
from PIL import Image

from app.ml.dataset import validate_dataset


def _create_dataset(root: Path, label_content: str = "0 0.5 0.5 0.2 0.2\n") -> Path:
    config_path = root / "soja.yaml"
    dataset_root = root / "dataset"
    for split in ("train", "val", "test"):
        image_directory = dataset_root / "images" / split
        label_directory = dataset_root / "labels" / split
        image_directory.mkdir(parents=True)
        label_directory.mkdir(parents=True)
        image_color = {"train": (10, 0, 0), "val": (20, 0, 0), "test": (30, 0, 0)}[split]
        Image.new("RGB", (20, 20), color=image_color).save(
            image_directory / "sample.png"
        )
        (label_directory / "sample.txt").write_text(label_content, encoding="utf-8")
    config_path.write_text(
        yaml.safe_dump(
            {
                "path": str(dataset_root),
                "train": "images/train",
                "val": "images/val",
                "test": "images/test",
                "names": {0: "grao_soja"},
            }
        ),
        encoding="utf-8",
    )
    return config_path


def test_validate_dataset_checks_all_splits_and_resolves_paths(tmp_path: Path) -> None:
    config_path = _create_dataset(tmp_path)

    dataset_root, config = validate_dataset(config_path)

    assert dataset_root == (tmp_path / "dataset").resolve()
    assert config["path"] == str(dataset_root)
    assert config["train"] == str(dataset_root / "images" / "train")
    assert config["val"] == str(dataset_root / "images" / "val")
    assert config["test"] == str(dataset_root / "images" / "test")


def test_validate_dataset_accepts_empty_labels_for_negative_images(tmp_path: Path) -> None:
    config_path = _create_dataset(tmp_path)
    for split in ("train", "val", "test"):
        label_path = tmp_path / "dataset" / "labels" / split / "sample.txt"
        label_path.write_text("", encoding="utf-8")

    validate_dataset(config_path)


def test_validate_dataset_requires_the_soybean_grain_class(tmp_path: Path) -> None:
    config_path = _create_dataset(tmp_path)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["names"] = {0: "soybean_pod"}
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    with pytest.raises(ValueError, match="grao_soja"):
        validate_dataset(config_path)


def test_validate_dataset_rejects_missing_and_invalid_labels(tmp_path: Path) -> None:
    config_path = _create_dataset(tmp_path)
    label_path = tmp_path / "dataset" / "labels" / "val" / "sample.txt"
    label_path.write_text("0 1.4 0.5 0.2 0.2\n", encoding="utf-8")

    with pytest.raises(ValueError, match="normalizadas"):
        validate_dataset(config_path)

    label_path.unlink()
    with pytest.raises(ValueError, match="Anotação ausente"):
        validate_dataset(config_path)


def test_validate_dataset_rejects_identical_images_across_splits(tmp_path: Path) -> None:
    config_path = _create_dataset(tmp_path)
    train_image = tmp_path / "dataset" / "images" / "train" / "sample.png"
    val_image = tmp_path / "dataset" / "images" / "val" / "sample.png"
    train_image_bytes = train_image.read_bytes()
    val_image.write_bytes(train_image_bytes)

    with pytest.raises(ValueError, match="Imagem duplicada"):
        validate_dataset(config_path)
