import json
from pathlib import Path

import pytest
import torch
from PIL import Image, ImageDraw

from app.experiments.field_validation.dataset import (
    import_labelme_annotation,
    register_image,
)
from app.ml.segmentation_dataset import (
    CLASS_NAMES,
    SoybeanSegmentationDataset,
    mask_to_labels,
    split_by_source,
    validate_voc_dataset,
)
from app.ml.segmentation_inference import resize_model_input
from app.ml.segmentation_model import SmallSoybeanUNet
from app.ml.train_segmentation import train_segmenter


def _create_voc_dataset(root: Path, group_count: int = 10) -> Path:
    dataset_root = root / "VOC2007"
    image_directory = dataset_root / "JPEGImages"
    mask_directory = dataset_root / "SegmentationClass"
    image_sets_directory = dataset_root / "ImageSets" / "Segmentation"
    image_directory.mkdir(parents=True)
    mask_directory.mkdir(parents=True)
    image_sets_directory.mkdir(parents=True)

    image_ids = []
    for group in range(1, group_count + 1):
        image_id = f"{group:04d}01"
        image_ids.append(image_id)
        Image.new("RGB", (40, 32), color=(20, 40, 60)).save(
            image_directory / f"{image_id}.jpg"
        )
        mask = Image.new("RGB", (40, 32), color=(0, 0, 0))
        mask.putpixel((0, 0), (128, 0, 0))
        mask.putpixel((1, 0), (0, 128, 0))
        mask.putpixel((2, 0), (128, 128, 0))
        mask.save(mask_directory / f"{image_id}.png")

    (image_sets_directory / "all.txt").write_text(
        "\n".join(image_ids), encoding="utf-8"
    )
    return dataset_root


def test_source_split_is_deterministic_and_keeps_families_disjoint() -> None:
    image_ids = [f"{group:04d}{variant:02d}" for group in range(1, 41) for variant in range(1, 21)]

    splits = split_by_source(image_ids, seed=42)
    repeated_splits = split_by_source(image_ids, seed=42)

    assert splits == repeated_splits
    source_groups = [
        {image_id[:4] for image_id in image_ids}
        for image_ids in (splits.train, splits.val, splits.test)
    ]
    assert [len(group_set) for group_set in source_groups] == [28, 6, 6]
    assert not (source_groups[0] & source_groups[1])
    assert not (source_groups[0] & source_groups[2])
    assert not (source_groups[1] & source_groups[2])


def test_validate_dataset_checks_matching_image_and_mask_pairs(tmp_path: Path) -> None:
    dataset_root = _create_voc_dataset(tmp_path)

    assert len(validate_voc_dataset(dataset_root)) == 10
    (dataset_root / "SegmentationClass" / "000101.png").unlink()
    with pytest.raises(ValueError, match="Máscara não encontrada"):
        validate_voc_dataset(dataset_root)


def test_mask_mapping_preserves_all_classes_and_antialiased_edges() -> None:
    mask = Image.new("RGB", (5, 1))
    mask.putdata(
        [
            (0, 0, 0),
            (128, 0, 0),
            (0, 128, 0),
            (128, 128, 0),
            (0, 63, 0),
        ]
    )

    labels = mask_to_labels(mask)

    assert labels.tolist() == [[0, 1, 2, 3, 0]]
    assert CLASS_NAMES == ("fundo", "grao_quebrado", "grao_intacto", "impureza")


def test_segmentation_dataset_returns_aligned_tensors(tmp_path: Path) -> None:
    dataset_root = _create_voc_dataset(tmp_path, group_count=3)
    dataset = SoybeanSegmentationDataset(dataset_root, ["000101"], image_size=32)

    image, labels = dataset[0]

    assert image.shape == (3, 26, 32)
    assert labels.shape == (26, 32)
    assert image.dtype == torch.float32
    assert labels.dtype == torch.int64


def test_small_unet_returns_four_class_logits_at_input_resolution() -> None:
    model = SmallSoybeanUNet()

    logits = model(torch.zeros((2, 3, 64, 80)))

    assert logits.shape == (2, len(CLASS_NAMES), 64, 80)


def test_inference_input_matches_training_input_resolution() -> None:
    image = Image.new("RGB", (41, 17), color=(120, 90, 50))

    model_image = resize_model_input(image, 320)

    assert model_image.size == (320, 256)


def test_training_writes_checkpoint_and_grouped_evaluation_report(
    tmp_path: Path,
) -> None:
    dataset_root = _create_voc_dataset(tmp_path, group_count=4)
    output_directory = tmp_path / "runs"

    checkpoint_path = train_segmenter(
        [
            "--data",
            str(dataset_root),
            "--output",
            str(output_directory),
            "--epochs",
            "1",
            "--batch",
            "2",
            "--imgsz",
            "32",
            "--device",
            "cpu",
        ]
    )

    assert checkpoint_path.is_file()
    report_path = checkpoint_path.parent / "metrics.json"
    assert report_path.is_file()
    report = report_path.read_text(encoding="utf-8")
    assert '"train": 2' in report
    assert '"val": 1' in report
    assert '"test": 1' in report


def test_training_can_fine_tune_with_family_split_field_annotations(
    tmp_path: Path,
) -> None:
    voc_root = _create_voc_dataset(tmp_path / "voc", group_count=4)
    field_root = tmp_path / "field"
    for family in range(1, 5):
        image_path = tmp_path / f"field_{family:02d}.png"
        image = Image.new("RGB", (40, 32), (72, 81, 60))
        ImageDraw.Draw(image).rectangle((12, 10, 25, 20), fill=(220, 180, 90))
        image.save(image_path)
        register_image(
            image_path,
            field_root,
            f"field_{family:02d}",
            source_family_id=f"family_{family:02d}",
            source_origin_id=f"origin_{family:02d}",
            capture_session_id=f"session_{family:02d}",
            scenario_group="intact_grains_soil",
            hard_negative_types=["soil"],
            surface_category="soil",
            lighting_category="shade",
        )
        labelme_path = tmp_path / f"field_{family:02d}_labels.json"
        labelme_path.write_text(
            json.dumps(
                {
                    "imageWidth": 40,
                    "imageHeight": 32,
                    "shapes": [
                        {
                            "label": "grao_intacto",
                            "shape_type": "polygon",
                            "points": [[12, 10], [25, 10], [25, 20], [12, 20]],
                        },
                        {
                            "label": "solo",
                            "shape_type": "polygon",
                            "points": [[0, 0], [10, 0], [10, 31], [0, 31]],
                        },
                    ],
                }
            ),
            encoding="utf-8",
        )
        import_labelme_annotation(
            field_root, f"field_{family:02d}", labelme_path
        )

    initial_checkpoint = tmp_path / "baseline.pt"
    torch.save(
        {
            "model_state_dict": SmallSoybeanUNet().state_dict(),
            "class_names": CLASS_NAMES,
            "image_size": 32,
        },
        initial_checkpoint,
    )
    checkpoint_path = train_segmenter(
        [
            "--data",
            str(voc_root),
            "--field-data",
            str(field_root),
            "--initial-checkpoint",
            str(initial_checkpoint),
            "--output",
            str(tmp_path / "runs"),
            "--epochs",
            "1",
            "--batch",
            "2",
            "--imgsz",
            "32",
            "--device",
            "cpu",
        ]
    )

    report = json.loads(
        (checkpoint_path.parent / "metrics.json").read_text(encoding="utf-8")
    )
    field_groups = report["source_groups"]["field"]
    assert report["images"]["field_train"] == 2
    assert report["images"]["field_val"] == 1
    assert report["images"]["field_test"] == 1
    assert report["field_validation"] is not None
    assert report["field_test"] is not None
    assert report["initial_checkpoint"] == str(initial_checkpoint.resolve())
    assert not (set(field_groups["train"]) & set(field_groups["val"]))
    assert not (set(field_groups["train"]) & set(field_groups["test"]))
    assert not (set(field_groups["val"]) & set(field_groups["test"]))
