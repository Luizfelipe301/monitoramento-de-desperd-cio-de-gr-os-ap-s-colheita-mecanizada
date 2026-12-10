import json

import numpy as np
from PIL import Image

from app.experiments.field_validation.dataset import (
    FIELD_SEMANTIC_CLASSES,
    FIELD_SEMANTIC_ENCODING,
    register_image,
)
from app.experiments.field_validation.intake import (
    _split_with_duplicate_groups,
    validate_field_training_intake,
)


def test_intake_reports_low_resolution_and_missing_masks(tmp_path) -> None:
    source = tmp_path / "source.png"
    Image.new("RGB", (800, 600), (80, 90, 60)).save(source)
    dataset_root = tmp_path / "field_data"
    register_image(
        source,
        dataset_root,
        "field_001",
        source_family_id="family_001",
        source_origin_id="origin_001",
        capture_session_id="session_001",
        scenario_group="intact_grains_soil",
    )

    report = validate_field_training_intake(dataset_root)

    assert report["status"] == "invalid"
    assert any("abaixo do mínimo" in error for error in report["errors"])
    assert any("máscara semântica" in error for error in report["errors"])
    assert any("incompleta" in error for error in report["errors"])


def test_intake_flags_exact_duplicate_images(tmp_path) -> None:
    image_directory = tmp_path / "field_data" / "images"
    image_directory.mkdir(parents=True)
    source = image_directory / "frame_001.png"
    pixels = np.zeros((768, 1024, 3), dtype=np.uint8)
    pixels[100:300, 150:500] = (90, 140, 50)
    Image.fromarray(pixels).save(source)
    (image_directory / "frame_002.png").write_bytes(source.read_bytes())

    report = validate_field_training_intake(image_directory.parent)

    assert report["status"] == "invalid"
    assert report["duplicate_candidates"] == [
        {
            "image_ids": ["frame_001", "frame_002"],
            "type": "exact_bytes",
            "phash_distance": 0,
        }
    ]


def test_intake_rejects_invalid_class_ids_and_mismatched_mask_dimensions(
    tmp_path,
) -> None:
    source = tmp_path / "source.png"
    Image.new("RGB", (1024, 768), (80, 90, 60)).save(source)
    dataset_root = tmp_path / "field_data"
    annotation_path = register_image(
        source,
        dataset_root,
        "field_001",
        source_family_id="family_001",
        source_origin_id="origin_001",
        capture_session_id="session_001",
        scenario_group="intact_grains_soil",
    )
    record = json.loads(annotation_path.read_text(encoding="utf-8"))
    record.update(
        {
            "annotation_status": "semantic_and_instances_complete",
            "semantic_mask_file": "semantic_masks/field_001.png",
            "semantic_mask_encoding": FIELD_SEMANTIC_ENCODING,
            "semantic_classes": {
                "0": "background",
                "1": "broken_soybean_grain",
                "2": "intact_soybean_grain",
                "3": "impurity",
            },
            "instance_mask_file": "instance_masks/field_001.png",
            "instances": [],
            "manual_grain_count": 0,
        }
    )
    annotation_path.write_text(json.dumps(record), encoding="utf-8")
    semantic_directory = dataset_root / "semantic_masks"
    instance_directory = dataset_root / "instance_masks"
    semantic_directory.mkdir()
    instance_directory.mkdir()
    Image.fromarray(np.full((768, 1024), 4, dtype=np.uint8)).save(
        semantic_directory / "field_001.png"
    )
    Image.fromarray(np.zeros((767, 1024), dtype=np.uint16)).save(
        instance_directory / "field_001.png"
    )

    report = validate_field_training_intake(dataset_root)

    assert report["status"] == "invalid"
    assert any("IDs de classe inválidos" in error for error in report["errors"])
    assert any("dimensões da máscara de instâncias diferem" in error for error in report["errors"])


def test_split_keeps_capture_groups_and_possible_duplicates_together() -> None:
    records = [
        {
            "image_id": f"image_{index:02d}",
            "source_family_id": f"family_{index:02d}",
            "source_dataset": "local_field",
            "source_origin_id": f"origin_{index:02d}",
            "capture_session_id": (
                "shared_session" if index in (2, 3) else f"session_{index:02d}"
            ),
        }
        for index in range(5)
    ]

    splits, group_by_image = _split_with_duplicate_groups(
        records, [("image_00", "image_01")], seed=13
    )
    split_by_image = {
        record["image_id"]: split_name
        for split_name, split_records in (
            ("train", splits.train),
            ("val", splits.val),
            ("test", splits.test),
        )
        for record in split_records
    }

    assert group_by_image["image_00"] == group_by_image["image_01"]
    assert group_by_image["image_02"] == group_by_image["image_03"]
    assert split_by_image["image_00"] == split_by_image["image_01"]
    assert split_by_image["image_02"] == split_by_image["image_03"]
    assert set(split_by_image) == {record["image_id"] for record in records}


def test_intake_writes_group_safe_splits_for_complete_records(tmp_path) -> None:
    dataset_root = tmp_path / "field_data"
    (dataset_root / "results").mkdir(parents=True)
    for index in range(3):
        source = tmp_path / f"source_{index}.png"
        pixels = np.random.default_rng(index).integers(
            0, 256, size=(768, 1024, 3), dtype=np.uint8
        )
        Image.fromarray(pixels).save(source)
        annotation_path = register_image(
            source,
            dataset_root,
            f"field_{index:02d}",
            source_family_id=f"family_{index:02d}",
            source_origin_id=f"origin_{index:02d}",
            capture_session_id=f"session_{index:02d}",
            scenario_group="soil_without_grains",
            hard_negative_types=["soil"],
        )
        record = json.loads(annotation_path.read_text(encoding="utf-8"))
        record.update(
            {
                "annotation_status": "semantic_and_instances_complete",
                "semantic_mask_file": f"semantic_masks/field_{index:02d}.png",
                "semantic_mask_encoding": FIELD_SEMANTIC_ENCODING,
                "semantic_classes": {
                    str(class_id): class_name
                    for class_id, class_name in FIELD_SEMANTIC_CLASSES.items()
                },
                "instance_mask_file": f"instance_masks/field_{index:02d}.png",
                "instances": [],
                "manual_grain_count": 0,
                "background_regions": [
                    {
                        "material_type": "soil",
                        "polygon": [[10, 10], [100, 10], [100, 100], [10, 100]],
                    }
                ],
            }
        )
        annotation_path.write_text(json.dumps(record), encoding="utf-8")
        for directory, dtype in (
            ("semantic_masks", np.uint8),
            ("instance_masks", np.uint16),
        ):
            mask_directory = dataset_root / directory
            mask_directory.mkdir(exist_ok=True)
            Image.fromarray(np.zeros((768, 1024), dtype=dtype)).save(
                mask_directory / f"field_{index:02d}.png"
            )

    report = validate_field_training_intake(
        dataset_root, write_splits=True, seed=13
    )

    assert report["status"] == "ready"
    assert report["ready_for_training"] is True
    assert report["split"]["path"] == "results/train_val_test_split.json"
    split_ids = report["split"]["image_ids"]
    assert set(split_ids["train"]) | set(split_ids["val"]) | set(split_ids["test"]) == {
        "field_00",
        "field_01",
        "field_02",
    }
    assert all(len(split_ids[split_name]) == 1 for split_name in split_ids)
    assert (
        dataset_root / "results" / "train_val_test_split.json"
    ).is_file()
