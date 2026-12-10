from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.nn import functional as torch_functional

from app.experiments.field_validation.dataset import (
    ANNOTATION_TEMPLATE_NAME,
    FIELD_SEMANTIC_ENCODING,
    load_semantic_labels,
    load_reference_masks,
    split_records_by_family,
    validate_dataset,
    validate_v2_metadata,
)
from app.experiments.field_validation.evaluation import (
    binary_metrics,
    connected_component_labels,
    instance_metrics,
)
from app.ml.segmentation_inference import (
    load_segmentation_model,
    predict_grain_probability,
    resize_model_input,
)
from app.ml.segmentation_dataset import CLASS_NAMES

GRAIN_PROBABILITY_THRESHOLD = 0.5
INSTANCE_METRIC_KEYS = (
    "predicted_objects",
    "reference_objects",
    "correctly_matched",
    "false_positives",
    "missed_objects",
    "merged_predictions",
    "fragmented_references",
)


def _read_records(dataset_root: Path) -> list[dict[str, Any]]:
    annotation_directory = dataset_root.resolve() / "annotations"
    if not annotation_directory.is_dir():
        raise ValueError(f"Pasta de anotações não encontrada: {annotation_directory}")
    validate_dataset(dataset_root)
    return [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(annotation_directory.glob("*.json"))
        if path.name != ANNOTATION_TEMPLATE_NAME
    ]


def _pixel_metrics(counts: dict[str, int]) -> dict[str, float | int | None]:
    true_positive = counts["true_positive_pixels"]
    false_positive = counts["false_positive_pixels"]
    false_negative = counts["false_negative_pixels"]
    true_negative = counts["true_negative_pixels"]
    union = true_positive + false_positive + false_negative
    precision_denominator = true_positive + false_positive
    recall_denominator = true_positive + false_negative
    precision = (
        true_positive / precision_denominator if precision_denominator else None
    )
    recall = true_positive / recall_denominator if recall_denominator else None
    return {
        "iou": true_positive / union if union else None,
        "precision": precision,
        "recall": recall,
        "f1": (
            2 * precision * recall / (precision + recall)
            if precision is not None
            and recall is not None
            and precision + recall
            else None
        ),
        "pixel_accuracy": (
            (true_positive + true_negative) / counts["pixel_count"]
            if counts["pixel_count"]
            else None
        ),
        "false_positive_background_pixels": false_positive,
        "missed_grain_pixels": false_negative,
        "pixel_count": counts["pixel_count"],
    }


def _add_pixel_counts(
    aggregate: dict[str, int], prediction: np.ndarray, reference: np.ndarray
) -> None:
    metrics = binary_metrics(prediction, reference)
    aggregate["true_positive_pixels"] = (
        aggregate.get("true_positive_pixels", 0)
        + int(metrics["true_positive_pixels"] or 0)
    )
    aggregate["false_positive_pixels"] = (
        aggregate.get("false_positive_pixels", 0)
        + int(metrics["false_positive_pixels"] or 0)
    )
    aggregate["false_negative_pixels"] = (
        aggregate.get("false_negative_pixels", 0)
        + int(metrics["false_negative_pixels"] or 0)
    )
    truth = reference > 0
    predicted = prediction > 0
    aggregate["true_negative_pixels"] = (
        aggregate.get("true_negative_pixels", 0)
        + int(np.count_nonzero(~predicted & ~truth))
    )
    aggregate["pixel_count"] = (
        aggregate.get("pixel_count", 0) + int(reference.size)
    )


def _predict_class_probabilities(
    image: Image.Image,
    model: torch.nn.Module,
    device: torch.device,
    image_size: int,
) -> np.ndarray:
    model_image = resize_model_input(image, image_size)
    pixels = np.asarray(model_image, dtype=np.float32) / 255
    model_input = torch.from_numpy(np.transpose(pixels, (2, 0, 1)).copy())
    model_input = model_input.unsqueeze(0).to(device)
    with torch.inference_mode():
        probabilities = torch_functional.softmax(model(model_input), dim=1)[0]
    restored = np.stack(
        [
            cv2.resize(
                probabilities[class_id].cpu().numpy(),
                image.size,
                interpolation=cv2.INTER_LINEAR,
            )
            for class_id in range(len(CLASS_NAMES))
        ],
        axis=-1,
    )
    return np.clip(restored, 0, 1)


def _add_class_counts(
    aggregate: np.ndarray, prediction: np.ndarray, reference: np.ndarray
) -> None:
    if prediction.shape != reference.shape:
        raise ValueError("Predição e referência semânticas devem ter a mesma resolução.")
    if (
        prediction.size
        and (prediction.min() < 0 or prediction.max() >= len(CLASS_NAMES))
    ) or (
        reference.size
        and (reference.min() < 0 or reference.max() >= len(CLASS_NAMES))
    ):
        raise ValueError("Predição ou referência contém IDs de classe inválidos.")
    encoded = reference.astype(np.int64) * len(CLASS_NAMES) + prediction
    aggregate += np.bincount(
        encoded.ravel(), minlength=len(CLASS_NAMES) ** 2
    ).reshape(len(CLASS_NAMES), len(CLASS_NAMES))


def _summarize_classes(confusion: np.ndarray) -> dict[str, Any]:
    per_class: dict[str, dict[str, float | int | None]] = {}
    matrix: dict[str, dict[str, int]] = {}
    for true_id, true_name in enumerate(CLASS_NAMES):
        true_positive = int(confusion[true_id, true_id])
        reference_pixels = int(confusion[true_id, :].sum())
        predicted_pixels = int(confusion[:, true_id].sum())
        union = reference_pixels + predicted_pixels - true_positive
        per_class[true_name] = {
            "iou": true_positive / union if union else None,
            "precision": (
                true_positive / predicted_pixels if predicted_pixels else None
            ),
            "recall": (
                true_positive / reference_pixels if reference_pixels else None
            ),
            "reference_pixels": reference_pixels,
            "predicted_pixels": predicted_pixels,
        }
        matrix[true_name] = {
            predicted_name: int(confusion[true_id, predicted_id])
            for predicted_id, predicted_name in enumerate(CLASS_NAMES)
        }
    return {
        "classes": per_class,
        "confusion_matrix_pixels_true_by_predicted": matrix,
        "pixel_count": int(confusion.sum()),
    }


def _negative_region_mask(
    regions: list[dict[str, Any]], image_size: tuple[int, int]
) -> np.ndarray:
    mask = Image.new("1", image_size, 0)
    drawer = ImageDraw.Draw(mask)
    for region in regions:
        points = [
            (round(float(point[0])), round(float(point[1])))
            for point in region["polygon"]
        ]
        drawer.polygon(points, fill=1)
    return np.asarray(mask, dtype=bool)


def _summarize_negative_regions(
    counts_by_type: dict[str, dict[str, int]],
) -> dict[str, dict[str, float | int]]:
    return {
        material_type: {
            **counts,
            "false_positive_rate": (
                counts["false_positive_pixels"] / counts["region_pixels"]
                if counts["region_pixels"]
                else 0.0
            ),
        }
        for material_type, counts in sorted(counts_by_type.items())
    }


def _summarize_instances(
    per_image_metrics: list[dict[str, int | float]],
) -> dict[str, int | float]:
    totals = {
        key: sum(int(metrics[key]) for metrics in per_image_metrics)
        for key in INSTANCE_METRIC_KEYS
    }
    predicted = totals["predicted_objects"]
    reference = totals["reference_objects"]
    totals["precision"] = (
        totals["correctly_matched"] / predicted if predicted else 0.0
    )
    totals["recall"] = (
        totals["correctly_matched"] / reference if reference else 0.0
    )
    totals["evaluated_images"] = len(per_image_metrics)
    return totals


def _evaluate_model(
    dataset_root: Path,
    records: list[dict[str, Any]],
    checkpoint_path: Path,
) -> dict[str, Any]:
    model, device, image_size = load_segmentation_model(checkpoint_path)
    overall_counts: dict[str, int] = {}
    surface_counts: dict[str, dict[str, int]] = {}
    lighting_counts: dict[str, dict[str, int]] = {}
    arrangement_counts: dict[str, dict[str, int]] = {}
    camera_counts: dict[str, dict[str, int]] = {}
    distance_counts: dict[str, dict[str, int]] = {}
    surface_lighting_counts: dict[str, dict[str, int]] = {}
    family_counts: dict[str, dict[str, int]] = {}
    source_counts: dict[str, dict[str, int]] = {}
    scenario_counts: dict[str, dict[str, int]] = {}
    negative_type_counts: dict[str, dict[str, int]] = {}
    negative_region_counts: dict[str, dict[str, int]] = {}
    class_counts = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=np.int64)
    scenario_class_counts: dict[str, np.ndarray] = {}
    per_image_instance_metrics: list[dict[str, int | float]] = []
    per_image_results: list[dict[str, Any]] = []
    elapsed_seconds: list[float] = []
    evaluated_records = 0

    for record in records:
        reference, instance_reference = load_reference_masks(dataset_root, record)
        if reference is None:
            continue
        semantic_labels = load_semantic_labels(dataset_root, record)
        image_path = (dataset_root.resolve() / record["image_file"]).resolve()
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = perf_counter()
        probability = predict_grain_probability(image, model, device, image_size)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed_seconds.append(perf_counter() - started)
        prediction = probability >= GRAIN_PROBABILITY_THRESHOLD
        image_counts: dict[str, int] = {}
        _add_pixel_counts(image_counts, prediction, reference)
        _add_pixel_counts(overall_counts, prediction, reference)
        conditions = record.get("capture_conditions", {})
        family_id = record.get("source_family_id", record["image_id"])
        _add_pixel_counts(
            family_counts.setdefault(family_id, {}), prediction, reference
        )
        surface = conditions.get("surface_category", "unrecorded")
        lighting = conditions.get("lighting_category", "unrecorded")
        arrangement = conditions.get("grain_arrangement_category", "unrecorded")
        camera = conditions.get("camera") or "unrecorded"
        distance = conditions.get("distance_cm")
        distance_group = (
            f"{distance:g}cm" if isinstance(distance, (int, float)) else "unrecorded"
        )
        _add_pixel_counts(
            surface_counts.setdefault(surface, {}), prediction, reference
        )
        _add_pixel_counts(
            lighting_counts.setdefault(lighting, {}), prediction, reference
        )
        _add_pixel_counts(
            arrangement_counts.setdefault(arrangement, {}), prediction, reference
        )
        _add_pixel_counts(
            camera_counts.setdefault(camera, {}), prediction, reference
        )
        _add_pixel_counts(
            distance_counts.setdefault(distance_group, {}), prediction, reference
        )
        _add_pixel_counts(
            surface_lighting_counts.setdefault(
                f"surface={surface}|lighting={lighting}", {}
            ),
            prediction,
            reference,
        )
        source_dataset = record.get("source_dataset", "local_field")
        scenario_group = record.get("scenario_group", "unassigned")
        _add_pixel_counts(
            source_counts.setdefault(source_dataset, {}), prediction, reference
        )
        _add_pixel_counts(
            scenario_counts.setdefault(scenario_group, {}), prediction, reference
        )
        for negative_type in record.get("hard_negative_types", []):
            _add_pixel_counts(
                negative_type_counts.setdefault(negative_type, {}),
                prediction,
                reference,
            )
        negative_regions = record.get("impurity_regions", []) + record.get(
            "background_regions", []
        )
        regions_by_type: dict[str, list[dict[str, Any]]] = {}
        for region in negative_regions:
            regions_by_type.setdefault(region["material_type"], []).append(region)
        for material_type, regions in regions_by_type.items():
            region_mask = _negative_region_mask(regions, image.size)
            region_pixels = int(np.count_nonzero(region_mask))
            counts = negative_region_counts.setdefault(
                material_type,
                {
                    "false_positive_pixels": 0,
                    "region_pixels": 0,
                    "evaluated_images": 0,
                },
            )
            counts["false_positive_pixels"] += int(
                np.count_nonzero((prediction > 0) & region_mask)
            )
            counts["region_pixels"] += region_pixels
            counts["evaluated_images"] += 1

        class_metrics_for_image = None
        if (
            semantic_labels is not None
            and record.get("semantic_mask_encoding") == FIELD_SEMANTIC_ENCODING
        ):
            class_prediction = _predict_class_probabilities(
                image, model, device, image_size
            ).argmax(axis=-1)
            _add_class_counts(class_counts, class_prediction, semantic_labels)
            scenario_class_counts.setdefault(
                scenario_group,
                np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=np.int64),
            )
            _add_class_counts(
                scenario_class_counts[scenario_group],
                class_prediction,
                semantic_labels,
            )
            class_metrics_for_image = _summarize_classes(
                np.bincount(
                    (
                        semantic_labels.astype(np.int64) * len(CLASS_NAMES)
                        + class_prediction
                    ).ravel(),
                    minlength=len(CLASS_NAMES) ** 2,
                ).reshape(len(CLASS_NAMES), len(CLASS_NAMES))
            )
        evaluated_records += 1

        instance_metrics_for_image = None
        if instance_reference is not None:
            predicted_instances = connected_component_labels(
                prediction.astype(np.uint8), min_area=1
            )
            metrics = instance_metrics(predicted_instances, instance_reference)
            per_image_instance_metrics.append(metrics)
            instance_metrics_for_image = metrics
        per_image_results.append(
            {
                "image_id": record["image_id"],
                "source_family_id": family_id,
                "source_dataset": source_dataset,
                "scenario_group": scenario_group,
                "hard_negative_types": record.get("hard_negative_types", []),
                "capture_conditions": conditions,
                "processing_seconds": elapsed_seconds[-1],
                "pixel_metrics": _pixel_metrics(image_counts),
                "class_metrics": class_metrics_for_image,
                "instance_metrics": instance_metrics_for_image,
            }
        )

    return {
        "checkpoint": str(checkpoint_path.resolve()),
        "evaluated_images": evaluated_records,
        "inference_seconds_mean": (
            float(np.mean(elapsed_seconds)) if elapsed_seconds else None
        ),
        "inference_seconds_by_image": elapsed_seconds,
        "overall": _pixel_metrics(overall_counts) if evaluated_records else None,
        "by_surface": {
            key: _pixel_metrics(counts) for key, counts in sorted(surface_counts.items())
        },
        "by_family": {
            key: _pixel_metrics(counts) for key, counts in sorted(family_counts.items())
        },
        "by_lighting": {
            key: _pixel_metrics(counts)
            for key, counts in sorted(lighting_counts.items())
        },
        "by_grain_arrangement": {
            key: _pixel_metrics(counts)
            for key, counts in sorted(arrangement_counts.items())
        },
        "by_camera": {
            key: _pixel_metrics(counts) for key, counts in sorted(camera_counts.items())
        },
        "by_distance_cm": {
            key: _pixel_metrics(counts)
            for key, counts in sorted(distance_counts.items())
        },
        "by_surface_and_lighting": {
            key: _pixel_metrics(counts)
            for key, counts in sorted(surface_lighting_counts.items())
        },
        "by_source_dataset": {
            key: _pixel_metrics(counts) for key, counts in sorted(source_counts.items())
        },
        "by_scenario_group": {
            key: _pixel_metrics(counts)
            for key, counts in sorted(scenario_counts.items())
        },
        "by_hard_negative_type": {
            key: _pixel_metrics(counts)
            for key, counts in sorted(negative_type_counts.items())
        },
        "by_negative_material_region": _summarize_negative_regions(
            negative_region_counts
        ),
        "class_metrics": (
            _summarize_classes(class_counts)
            if class_counts.sum()
            else None
        ),
        "class_metrics_by_scenario_group": {
            key: _summarize_classes(counts)
            for key, counts in sorted(scenario_class_counts.items())
        },
        "instances": (
            _summarize_instances(per_image_instance_metrics)
            if per_image_instance_metrics
            else None
        ),
        "per_image": per_image_results,
    }


def evaluate_field_models(
    dataset_root: Path,
    baseline_checkpoint: Path,
    candidate_checkpoint: Path | None = None,
    split: str = "test",
    seed: int = 42,
) -> dict[str, Any]:
    if split not in ("val", "test"):
        raise ValueError("split precisa ser 'val' ou 'test'.")
    if seed < 0:
        raise ValueError("seed não pode ser negativo.")

    dataset_root = dataset_root.resolve()
    records = _read_records(dataset_root)
    if records and any(record.get("schema_version") == 4 for record in records):
        try:
            validate_v2_metadata(dataset_root, records)
        except ValueError as error:
            report = {
                "evaluation": "field_model_comparison",
                "split": split,
                "seed": seed,
                "threshold": GRAIN_PROBABILITY_THRESHOLD,
                "total_registered_images": len(records),
                "annotated_images": sum(
                    bool(record.get("semantic_mask_file")) for record in records
                ),
                "status": "dataset_not_v2_ready",
                "blockers": [str(error)],
                "models": {},
            }
            return report
    annotated_records = [
        record for record in records if record.get("semantic_mask_file")
    ]
    report: dict[str, Any] = {
        "evaluation": "field_model_comparison",
        "split": split,
        "seed": seed,
        "threshold": GRAIN_PROBABILITY_THRESHOLD,
        "total_registered_images": len(records),
        "annotated_images": len(annotated_records),
        "models": {},
        "limitations": [
            "Métricas semânticas medem pixels e não confirmam a espécie.",
            "Métricas de instância usam componentes conectados e podem contar grãos encostados como um único objeto.",
            "O tempo informado mede inferência por imagem e exclui carregamento do checkpoint, leitura de arquivo e transporte HTTP.",
        ],
    }
    if not annotated_records:
        report["status"] = "no_annotated_images"
        report["split_families"] = {"train": [], "val": [], "test": []}
        report["split_provenance"] = {
            name: {
                "families": [],
                "capture_sessions": [],
                "source_origins": [],
            }
            for name in ("train", "val", "test")
        }
        return report

    splits = split_records_by_family(records, seed=seed)
    split_records = {
        "train": splits.train,
        "val": splits.val,
        "test": splits.test,
    }
    family_ids = {
        name: sorted(
            {
                record.get("source_family_id", record["image_id"])
                for record in split_records[name]
            }
        )
        for name in ("train", "val", "test")
    }
    split_provenance = {
        name: {
            "families": family_ids[name],
            "capture_sessions": sorted(
                {
                    record["capture_session_id"]
                    for record in split_records[name]
                    if record.get("capture_session_id") is not None
                }
            ),
            "source_origins": sorted(
                {
                    f"{record.get('source_dataset', 'local_field')}:"
                    f"{record['source_origin_id']}"
                    for record in split_records[name]
                    if record.get("source_origin_id") is not None
                }
            ),
        }
        for name in ("train", "val", "test")
    }
    selected_records = [
        record
        for record in split_records[split]
        if record.get("semantic_mask_file")
    ]
    report["split_families"] = family_ids
    report["split_provenance"] = split_provenance
    report["evaluated_image_ids"] = [
        record["image_id"] for record in selected_records
    ]
    if not selected_records:
        report["status"] = "no_annotated_images_in_split"
        return report
    report["status"] = "completed"
    checkpoints = {"baseline": baseline_checkpoint}
    if candidate_checkpoint is not None:
        checkpoints["candidate"] = candidate_checkpoint
    report["models"] = {
        name: _evaluate_model(dataset_root, selected_records, path)
        for name, path in checkpoints.items()
    }
    return report
