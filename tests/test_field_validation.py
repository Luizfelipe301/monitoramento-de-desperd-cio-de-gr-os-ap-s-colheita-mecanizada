import base64
import json
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import pytest
import torch

from app.experiments.field_validation.dataset import (
    FIELD_SEMANTIC_ENCODING,
    FieldSoybeanSegmentationDataset,
    import_labelme_annotation,
    load_reference_masks,
    register_image,
    split_records_by_family,
    validate_dataset,
)
from app.experiments.field_validation.cli import main
from app.experiments.field_validation.evaluation import (
    binary_metrics,
    connected_component_labels,
    distance_transform_labels,
    instance_metrics,
    watershed_labels,
)
from app.experiments.field_validation.knn_resolution import (
    _feature_region,
    segment_original_resolution,
    segment_reduced_resolution,
)
from app.schemas.analysis import PixelSample
from app.experiments.field_validation.manual_knn_service import (
    _feature_image,
    learn_image,
)
from app.experiments.field_validation import model_evaluation


def _image() -> Image.Image:
    image = Image.new("RGB", (96, 72), (24, 55, 24))
    draw = ImageDraw.Draw(image)
    draw.ellipse((18, 19, 40, 43), fill=(220, 180, 90))
    draw.ellipse((39, 19, 61, 43), fill=(220, 180, 90))
    return image


def _samples() -> list[PixelSample]:
    return [
        PixelSample(x=x / 95, y=y / 71, label=label)
        for x, y, label in (
            (25, 30, "grao"),
            (31, 31, "grao"),
            (35, 33, "grao"),
            (3, 3, "fundo"),
            (90, 3, "fundo"),
            (3, 68, "fundo"),
        )
    ]


def test_tiled_features_match_full_image_features() -> None:
    image = _image()
    _, full_features = _feature_image(image)
    tiled_features = np.empty_like(full_features)
    for y0 in range(0, image.height, 17):
        for x0 in range(0, image.width, 23):
            x1, y1 = min(image.width, x0 + 23), min(image.height, y0 + 17)
            tiled_features[y0:y1, x0:x1] = _feature_region(image, (x0, y0, x1, y1))

    np.testing.assert_array_equal(tiled_features, full_features)


def test_full_resolution_experiment_preserves_production_400px_path() -> None:
    image = _image()
    samples = _samples()
    reduced, _ = segment_reduced_resolution(image, samples)
    full_resolution, _, feature_tile_bytes = segment_original_resolution(
        image, samples, tile_size=19
    )
    production = learn_image(_image_bytes(image), samples)
    with Image.open(
        BytesIO(base64.b64decode(production.segmentation_mask_png_base64))
    ) as production_image:
        production_mask = np.asarray(production_image)[:, :, 1] > 0

    np.testing.assert_array_equal(reduced > 0, production_mask)
    np.testing.assert_array_equal(reduced, full_resolution)
    assert feature_tile_bytes <= 19 * 19 * 7 * np.dtype(np.float32).itemsize


def _image_bytes(image: Image.Image) -> bytes:
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_dataset_registers_image_and_imports_individual_touching_grains(
    tmp_path,
) -> None:
    source = tmp_path / "source.png"
    _image().save(source)
    dataset_root = tmp_path / "dataset"
    annotation_path = register_image(source, dataset_root, "field_001")
    labelme_path = tmp_path / "labels.json"
    labelme_path.write_text(
        json.dumps(
            {
                "imageWidth": 96,
                "imageHeight": 72,
                "shapes": [
                    {
                        "label": "grao_intacto",
                        "shape_type": "polygon",
                        "points": [[18, 20], [40, 20], [40, 43], [18, 43]],
                        "flags": {"partially_visible": True},
                    },
                    {
                        "label": "grao_quebrado",
                        "shape_type": "polygon",
                        "points": [[40, 20], [62, 20], [62, 43], [40, 43]],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    import_labelme_annotation(dataset_root, "field_001", labelme_path)
    report = validate_dataset(dataset_root)
    record = json.loads(annotation_path.read_text(encoding="utf-8"))
    semantic, instances = load_reference_masks(dataset_root, record)

    assert "count=2" in report[0]
    assert record["manual_grain_count"] == 2
    assert record["semantic_mask_encoding"] == "field_class_ids_v2"
    assert [item["class"] for item in record["instances"]] == [
        "grao_intacto",
        "grao_quebrado",
    ]
    assert record["instances"][0]["flags"] == {"partially_visible": True}
    assert semantic is not None and instances is not None
    assert set(np.unique(instances)) == {0, 1, 2}
    assert np.array_equal(semantic, instances > 0)
    with Image.open(dataset_root / record["semantic_mask_file"]) as semantic_image:
        labels = np.asarray(semantic_image)
    assert set(np.unique(labels)) == {0, 1, 2}
    assert labels[25, 25] == 2
    assert labels[25, 50] == 1


def test_dataset_rejects_traversal_and_duplicate_ids(tmp_path) -> None:
    source = tmp_path / "source.png"
    _image().save(source)
    dataset_root = tmp_path / "dataset"
    register_image(source, dataset_root, "field_001")

    with pytest.raises(ValueError, match="ID"):
        register_image(source, dataset_root, "../outside")
    with pytest.raises(FileExistsError):
        register_image(source, dataset_root, "field_001")


def test_registration_saves_capture_conditions_and_validates_distance(tmp_path) -> None:
    source = tmp_path / "source.png"
    _image().save(source)
    dataset_root = tmp_path / "dataset"
    annotation_path = register_image(
        source,
        dataset_root,
        "field_001",
        source_family_id="session_01_area_02",
        source_dataset="local_field",
        source_origin_id="capture_001",
        capture_session_id="session_01",
        scenario_group="grains_with_straw",
        hard_negative_types=["straw"],
        surface_category="straw",
        lighting_category="irregular",
        grain_arrangement_category="touching",
        camera="camera-model",
        distance_cm=45,
        surface_details="dry soil and straw",
        lighting_details="side shadow",
        notes="focus checked",
    )
    record = json.loads(annotation_path.read_text(encoding="utf-8"))

    assert record["schema_version"] == 4
    assert record["source_family_id"] == "session_01_area_02"
    assert record["source_dataset"] == "local_field"
    assert record["source_origin_id"] == "capture_001"
    assert record["capture_session_id"] == "session_01"
    assert record["scenario_group"] == "grains_with_straw"
    assert record["hard_negative_types"] == ["straw"]
    assert record["capture_conditions"]["grain_arrangement_category"] == "touching"
    assert record["capture_conditions"]["distance_cm"] == 45
    assert validate_dataset(dataset_root)

    with pytest.raises(ValueError, match="positiva e finita"):
        register_image(
            source,
            dataset_root,
            "field_002",
            distance_cm=float("inf"),
        )


def test_family_split_keeps_sessions_and_source_origins_together() -> None:
    records = [
        {
            "image_id": f"image_{index:02d}",
            "source_family_id": f"family_{index:02d}",
            "source_dataset": "local_field",
            "capture_session_id": (
                "shared_session" if index in (0, 1) else f"session_{index:02d}"
            ),
            "source_origin_id": (
                "shared_origin" if index in (2, 3) else f"origin_{index:02d}"
            ),
        }
        for index in range(10)
    ]

    splits = split_records_by_family(records, seed=13)
    split_by_image = {
        record["image_id"]: split_name
        for split_name, split_records in (
            ("train", splits.train),
            ("val", splits.val),
            ("test", splits.test),
        )
        for record in split_records
    }

    assert split_by_image["image_00"] == split_by_image["image_01"]
    assert split_by_image["image_02"] == split_by_image["image_03"]
    assert set(split_by_image) == {record["image_id"] for record in records}


def test_labelme_preserves_impurity_subtypes_as_class_three(tmp_path) -> None:
    source = tmp_path / "source.png"
    _image().save(source)
    dataset_root = tmp_path / "dataset"
    annotation_path = register_image(
        source,
        dataset_root,
        "field_001",
        scenario_group="vegetation_without_grains",
    )
    labelme_path = tmp_path / "labels.json"
    labelme_path.write_text(
        json.dumps(
            {
                "imageWidth": 96,
                "imageHeight": 72,
                "shapes": [
                    {
                        "label": "folha_verde",
                        "shape_type": "polygon",
                        "points": [[10, 10], [25, 10], [25, 25], [10, 25]],
                    },
                    {
                        "label": "solo",
                        "shape_type": "polygon",
                        "points": [[35, 35], [50, 35], [50, 50], [35, 50]],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    import_labelme_annotation(dataset_root, "field_001", labelme_path)
    record = json.loads(annotation_path.read_text(encoding="utf-8"))
    labels = np.asarray(
        Image.open(dataset_root / record["semantic_mask_file"])
    )

    assert record["manual_grain_count"] == 0
    assert record["hard_negative_types"] == ["green_leaf", "soil"]
    assert record["impurity_regions"][0]["material_type"] == "green_leaf"
    assert record["background_regions"][0]["material_type"] == "soil"
    assert set(np.unique(labels)) == {0, 3}
    assert record["semantic_mask_encoding"] == FIELD_SEMANTIC_ENCODING


def test_field_segmentation_dataset_preserves_semantic_grain_classes(
    tmp_path,
) -> None:
    source = tmp_path / "source.png"
    _image().save(source)
    dataset_root = tmp_path / "dataset"
    annotation_path = register_image(source, dataset_root, "field_001")
    record = json.loads(annotation_path.read_text(encoding="utf-8"))
    record["semantic_mask_file"] = "semantic_masks/field_001.png"
    record["semantic_mask_encoding"] = "field_class_ids_v2"
    mask = np.zeros((72, 96), dtype=np.uint8)
    mask[10:20, 10:20] = 1
    mask[20:30, 20:30] = 2
    mask[30:40, 30:40] = 3
    mask_path = dataset_root / record["semantic_mask_file"]
    mask_path.parent.mkdir(parents=True)
    Image.fromarray(mask).save(mask_path)

    dataset = FieldSoybeanSegmentationDataset(dataset_root, [record], image_size=32)
    image_tensor, labels = dataset[0]

    assert image_tensor.shape == (3, 26, 32)
    assert labels.shape == (26, 32)
    assert set(np.unique(labels.numpy())) == {0, 1, 2, 3}


def test_labelme_rejects_generic_or_unrecognized_grain_labels(tmp_path) -> None:
    source = tmp_path / "source.png"
    _image().save(source)
    dataset_root = tmp_path / "dataset"
    register_image(source, dataset_root, "field_001")
    labelme_path = tmp_path / "labels.json"
    labelme_path.write_text(
        json.dumps(
            {
                "imageWidth": 96,
                "imageHeight": 72,
                "shapes": [
                    {
                        "label": "grao_de_soja",
                        "shape_type": "polygon",
                        "points": [[10, 10], [20, 10], [20, 20], [10, 20]],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="não distingue"):
        import_labelme_annotation(dataset_root, "field_001", labelme_path)


def test_labelme_rejects_a_different_image_with_matching_dimensions(tmp_path) -> None:
    source = tmp_path / "source.png"
    _image().save(source)
    dataset_root = tmp_path / "dataset"
    register_image(source, dataset_root, "field_001")
    labelme_path = tmp_path / "labels.json"
    labelme_path.write_text(
        json.dumps(
            {
                "imagePath": "another_photo.png",
                "imageWidth": 96,
                "imageHeight": 72,
                "shapes": [],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="outra fotografia"):
        import_labelme_annotation(dataset_root, "field_001", labelme_path)


def test_instance_metrics_report_merge_fragment_and_pixel_scores() -> None:
    reference = np.zeros((20, 20), dtype=np.uint16)
    reference[2:10, 2:8] = 1
    reference[2:10, 8:14] = 2
    merged_prediction = np.zeros_like(reference)
    merged_prediction[2:10, 2:14] = 1
    merge_metrics = instance_metrics(merged_prediction, reference)

    fragmented_reference = np.zeros_like(reference)
    fragmented_reference[2:10, 2:14] = 1
    fragmented_prediction = np.zeros_like(reference)
    fragmented_prediction[2:10, 2:8] = 1
    fragmented_prediction[2:10, 8:14] = 2
    fragment_metrics = instance_metrics(fragmented_prediction, fragmented_reference)

    assert merge_metrics["merged_predictions"] == 1
    assert merge_metrics["missed_objects"] == 1
    assert fragment_metrics["fragmented_references"] == 1
    assert fragment_metrics["false_positives"] == 1
    assert binary_metrics(merged_prediction, reference)["iou"] == 1


def test_experimental_methods_run_without_treating_components_as_ground_truth() -> None:
    mask = np.zeros((48, 48), dtype=np.uint8)
    cv2 = pytest.importorskip("cv2")
    cv2.circle(mask, (17, 24), 9, 1, -1)
    cv2.circle(mask, (31, 24), 9, 1, -1)
    image = np.zeros((48, 48, 3), dtype=np.uint8)
    image[mask > 0] = (220, 180, 90)

    connected = connected_component_labels(mask, min_area=2)
    distance = distance_transform_labels(
        mask, min_area=2, min_distance=6, min_peak_height=3
    )
    watershed = watershed_labels(
        mask, image, min_area=2, min_distance=6, min_peak_height=3
    )

    assert connected.max() == 1
    assert distance.max() == 2
    assert watershed.shape == mask.shape
    assert watershed.max() >= 1
    assert np.all(watershed[mask == 0] == 0)


def test_compare_cli_reports_resolution_metrics_and_object_method_times(
    tmp_path,
) -> None:
    image = Image.new("RGB", (640, 480), (24, 55, 24))
    draw = ImageDraw.Draw(image)
    reference = Image.new("L", image.size, 0)
    reference_draw = ImageDraw.Draw(reference)
    for center_x in (160, 320, 480):
        bounds = (center_x - 30, 210, center_x + 30, 270)
        draw.ellipse(bounds, fill=(220, 180, 90))
        reference_draw.ellipse(bounds, fill=255)
    source_path = tmp_path / "field.png"
    image.save(source_path)
    dataset_root = tmp_path / "dataset"
    annotation_path = register_image(source_path, dataset_root, "field_002")
    record = json.loads(annotation_path.read_text(encoding="utf-8"))
    record["semantic_mask_file"] = "semantic_masks/field_002.png"
    record["manual_grain_count"] = 3
    record["counting_protocol"] = "Somente grãos inteiros visíveis"
    annotation_path.write_text(json.dumps(record), encoding="utf-8")
    reference_path = dataset_root / record["semantic_mask_file"]
    reference_path.parent.mkdir(parents=True)
    reference.save(reference_path)

    sample_path = tmp_path / "samples.json"
    sample_path.write_text(
        json.dumps(
            [
                {"x": x / 639, "y": y / 479, "label": label}
                for x, y, label in (
                    (160, 240, "grao"),
                    (320, 240, "grao"),
                    (480, 240, "grao"),
                    (10, 10, "fundo"),
                    (620, 10, "fundo"),
                    (10, 460, "fundo"),
                )
            ]
        ),
        encoding="utf-8",
    )
    output_root = tmp_path / "results"

    main(
        [
            "compare",
            "--image-id",
            "field_002",
            "--samples",
            str(sample_path),
            "--dataset-root",
            str(dataset_root),
            "--output",
            str(output_root),
            "--tile-size",
            "128",
        ]
    )

    report = json.loads((output_root / "field_002" / "comparison.json").read_text())
    assert report["mask_400_resolution"] == [400, 300]
    assert report["image_resolution"] == [640, 480]
    assert report["knn"]["semantic_pixel_metrics"]["original"]["iou"] is not None
    assert report["knn"]["400px_connected_components"] >= 0
    assert report["object_algorithms"]["instance_reference_available"] is False
    for method in report["object_algorithms"]["metrics"].values():
        assert method["processing_seconds"] >= 0
        assert method["instance_metrics"] is None


def test_field_model_evaluation_compares_checkpoints_by_held_out_families(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset_root = tmp_path / "field"
    for index in range(4):
        image_id = f"field_{index:03d}"
        image = Image.new("RGB", (32, 32), (20, 40, 20))
        draw = ImageDraw.Draw(image)
        draw.rectangle((8, 8, 20, 20), fill=(220, 180, 90))
        source_path = tmp_path / f"{image_id}.png"
        image.save(source_path)
        annotation_path = register_image(
            source_path,
            dataset_root,
            image_id,
            source_family_id=f"family_{index:03d}",
            surface_category="soil" if index % 2 else "straw",
            lighting_category="shade" if index % 2 else "sunlight",
            grain_arrangement_category=(
                "touching" if index % 2 else "isolated"
            ),
            camera="test camera",
            distance_cm=45,
        )
        record = json.loads(annotation_path.read_text(encoding="utf-8"))
        record["semantic_mask_file"] = f"semantic_masks/{image_id}.png"
        record["schema_version"] = 3
        record["semantic_mask_encoding"] = "field_class_ids_v1"
        record["annotation_status"] = "semantic_complete"
        mask = Image.new("L", (32, 32), 0)
        ImageDraw.Draw(mask).rectangle((8, 8, 20, 20), fill=1)
        mask_path = dataset_root / record["semantic_mask_file"]
        mask_path.parent.mkdir(parents=True, exist_ok=True)
        mask.save(mask_path)
        annotation_path.write_text(json.dumps(record), encoding="utf-8")

    monkeypatch.setattr(
        model_evaluation,
        "load_segmentation_model",
        lambda checkpoint: (checkpoint, torch.device("cpu"), 32),
    )
    def predict_field(
        image: Image.Image, model: object, device: object, image_size: int
    ) -> np.ndarray:
        assert model is not None
        assert device is not None
        assert image_size == 32
        return (np.asarray(image)[:, :, 0] > 200).astype(np.float32)

    monkeypatch.setattr(
        model_evaluation, "predict_grain_probability", predict_field
    )

    report = model_evaluation.evaluate_field_models(
        dataset_root,
        tmp_path / "baseline.pt",
        tmp_path / "candidate.pt",
        split="test",
    )

    groups = report["split_families"]
    assert not (set(groups["train"]) & set(groups["val"]))
    assert not (set(groups["train"]) & set(groups["test"]))
    assert not (set(groups["val"]) & set(groups["test"]))
    assert report["status"] == "completed"
    assert report["models"]["baseline"]["overall"]["iou"] == 1
    assert report["models"]["candidate"]["overall"]["pixel_accuracy"] == 1
    assert report["models"]["baseline"]["inference_seconds_mean"] >= 0
    assert report["models"]["baseline"]["by_surface"]
    assert report["models"]["baseline"]["by_family"]
    assert report["models"]["baseline"]["by_grain_arrangement"]
    assert report["models"]["baseline"]["by_distance_cm"]["45cm"]["pixel_count"] > 0


def test_field_model_evaluation_reports_class_and_negative_context_metrics(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset_root = tmp_path / "field"
    expected_mask = np.zeros((32, 32), dtype=np.uint8)
    expected_mask[8:21, 8:21] = 2
    expected_mask[2:6, 2:6] = 3
    for index in range(4):
        image_id = f"grain_{index:03d}"
        image = Image.new("RGB", (32, 32), (20, 40, 20))
        source_path = tmp_path / f"{image_id}.png"
        image.save(source_path)
        annotation_path = register_image(
            source_path,
            dataset_root,
            image_id,
            source_family_id=f"family_{index:03d}",
            source_origin_id=f"origin_{index:03d}",
            capture_session_id=f"session_{index:03d}",
            scenario_group="grains_with_straw",
            hard_negative_types=["straw"],
        )
        labelme_path = tmp_path / f"{image_id}_labels.json"
        labelme_path.write_text(
            json.dumps(
                {
                    "imageWidth": 32,
                    "imageHeight": 32,
                    "shapes": [
                        {
                            "label": "grao_intacto",
                            "shape_type": "polygon",
                            "points": [[8, 8], [20, 8], [20, 20], [8, 20]],
                        },
                        {
                            "label": "palha",
                            "shape_type": "polygon",
                            "points": [[2, 2], [5, 2], [5, 5], [2, 5]],
                        },
                    ],
                }
            ),
            encoding="utf-8",
        )
        import_labelme_annotation(dataset_root, image_id, labelme_path)

    monkeypatch.setattr(
        model_evaluation,
        "load_segmentation_model",
        lambda checkpoint: (checkpoint, torch.device("cpu"), 32),
    )
    monkeypatch.setattr(
        model_evaluation,
        "predict_grain_probability",
        lambda image, model, device, image_size: (expected_mask == 2).astype(
            np.float32
        ),
    )

    def class_probabilities(
        image: Image.Image, model: object, device: object, image_size: int
    ) -> np.ndarray:
        probabilities = np.zeros((32, 32, 4), dtype=np.float32)
        probabilities[:, :, 0] = 1
        probabilities[expected_mask == 2] = 0
        probabilities[expected_mask == 2, 2] = 1
        probabilities[expected_mask == 3] = 0
        probabilities[expected_mask == 3, 3] = 1
        return probabilities

    monkeypatch.setattr(
        model_evaluation, "_predict_class_probabilities", class_probabilities
    )

    report = model_evaluation.evaluate_field_models(
        dataset_root,
        tmp_path / "baseline.pt",
        split="test",
    )
    baseline = report["models"]["baseline"]

    assert baseline["by_scenario_group"]["grains_with_straw"]["iou"] == 1
    assert (
        baseline["by_hard_negative_type"]["straw"][
            "false_positive_background_pixels"
        ]
        == 0
    )
    assert (
        baseline["by_negative_material_region"]["straw"]["false_positive_rate"]
        == 0
    )
    assert baseline["class_metrics"]["classes"]["grao_intacto"]["iou"] == 1
    matrix = baseline["class_metrics"][
        "confusion_matrix_pixels_true_by_predicted"
    ]
    assert matrix["grao_intacto"]["grao_intacto"] > 0
    assert baseline["class_metrics_by_scenario_group"]["grains_with_straw"]


def test_field_model_evaluation_does_not_invent_metrics_without_annotations(
    tmp_path,
) -> None:
    dataset_root = tmp_path / "field"
    (dataset_root / "annotations").mkdir(parents=True)
    template = (
        Path(__file__).resolve().parents[1]
        / "datasets"
        / "field_validation"
        / "annotations"
        / "annotation.example.json"
    )
    (dataset_root / "annotations" / "annotation.example.json").write_text(
        template.read_text(encoding="utf-8"), encoding="utf-8"
    )

    report = model_evaluation.evaluate_field_models(
        dataset_root,
        tmp_path / "missing-baseline.pt",
    )

    assert report["status"] == "no_annotated_images"
    assert report["models"] == {}
    assert report["annotated_images"] == 0


def test_field_model_evaluation_blocks_incomplete_v2_records(tmp_path) -> None:
    source = tmp_path / "source.png"
    _image().save(source)
    dataset_root = tmp_path / "field"
    register_image(source, dataset_root, "field_001")

    report = model_evaluation.evaluate_field_models(
        dataset_root,
        tmp_path / "missing-baseline.pt",
    )

    assert report["status"] == "dataset_not_v2_ready"
    assert report["models"] == {}
    assert "sessão, origem" in report["blockers"][0]
