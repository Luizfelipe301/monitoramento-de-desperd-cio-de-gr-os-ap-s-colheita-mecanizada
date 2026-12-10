from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.nn import functional as torch_functional

from app.core.config import PROJECT_ROOT
from app.experiments.field_validation.evaluation import binary_metrics
from app.ml.segmentation_dataset import (
    CLASS_NAMES,
    mask_to_labels,
    split_by_source,
    validate_voc_dataset,
)
from app.ml.segmentation_inference import load_segmentation_model
from app.ml.segmentation_model import SmallSoybeanUNet


def _preserved_old_probability(
    image: Image.Image,
    model: SmallSoybeanUNet,
    device: torch.device,
    image_size: int,
) -> np.ndarray:
    target_height = round(image_size * 0.8)
    scale = min(image_size / image.width, target_height / image.height)
    width = max(32, round(image.width * scale))
    height = max(32, round(image.height * scale))
    model_image = image.resize((width, height), Image.Resampling.BILINEAR)
    pixels = np.asarray(model_image, dtype=np.float32) / 255
    model_input = torch.from_numpy(np.transpose(pixels, (2, 0, 1)).copy())
    model_input = model_input.unsqueeze(0).to(device)
    with torch.inference_mode():
        probabilities = torch_functional.softmax(model(model_input), dim=1)[0]
        grain = probabilities[[1, 2]].sum(dim=0)
    restored = cv2.resize(
        grain.cpu().numpy(),
        image.size,
        interpolation=cv2.INTER_LINEAR,
    )
    return np.clip(restored, 0, 1)


def _exact_candidate_probability(
    image: Image.Image,
    model: SmallSoybeanUNet,
    device: torch.device,
    image_size: int,
) -> np.ndarray:
    target_height = round(image_size * 0.8)
    model_image = image.resize(
        (image_size, target_height),
        Image.Resampling.BILINEAR,
    )
    pixels = np.asarray(model_image, dtype=np.float32) / 255
    model_input = torch.from_numpy(np.transpose(pixels, (2, 0, 1)).copy())
    model_input = model_input.unsqueeze(0).to(device)
    with torch.inference_mode():
        probabilities = torch_functional.softmax(model(model_input), dim=1)[0]
        grain = probabilities[[1, 2]].sum(dim=0)
    restored = cv2.resize(
        grain.cpu().numpy(),
        image.size,
        interpolation=cv2.INTER_LINEAR,
    )
    return np.clip(restored, 0, 1)


def _preserved_old_class_map(
    image: Image.Image,
    model: SmallSoybeanUNet,
    device: torch.device,
    image_size: int,
) -> np.ndarray:
    target_height = round(image_size * 0.8)
    scale = min(image_size / image.width, target_height / image.height)
    width = max(32, round(image.width * scale))
    height = max(32, round(image.height * scale))
    model_image = image.resize((width, height), Image.Resampling.BILINEAR)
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
    return np.asarray(np.argmax(restored, axis=-1), dtype=np.uint8)


def _exact_candidate_class_map(
    image: Image.Image,
    model: SmallSoybeanUNet,
    device: torch.device,
    image_size: int,
) -> np.ndarray:
    target_height = round(image_size * 0.8)
    model_image = image.resize(
        (image_size, target_height),
        Image.Resampling.BILINEAR,
    )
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
    return np.asarray(np.argmax(restored, axis=-1), dtype=np.uint8)


def _binary_metrics(counts: dict[str, int]) -> dict[str, float | int | None]:
    tp = counts["true_positive_pixels"]
    fp = counts["false_positive_pixels"]
    fn = counts["false_negative_pixels"]
    union = tp + fp + fn
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    dice = (
        2 * tp / (2 * tp + fp + fn)
        if 2 * tp + fp + fn
        else None
    )
    return {
        "iou": tp / union if union else None,
        "dice": dice,
        "precision": precision,
        "recall": recall,
        "true_positive_pixels": tp,
        "false_positive_pixels": fp,
        "false_negative_pixels": fn,
    }


def _add_binary(
    aggregate: dict[str, int],
    prediction: np.ndarray,
    reference: np.ndarray,
) -> None:
    metrics = binary_metrics(prediction, reference)
    for key in (
        "true_positive_pixels",
        "false_positive_pixels",
        "false_negative_pixels",
    ):
        aggregate[key] = aggregate.get(key, 0) + int(metrics[key] or 0)


def _class_counts(
    prediction: np.ndarray,
    reference: np.ndarray,
) -> np.ndarray:
    encoded = reference.astype(np.int64) * len(CLASS_NAMES) + prediction
    return np.bincount(
        encoded.ravel(),
        minlength=len(CLASS_NAMES) ** 2,
    ).reshape(len(CLASS_NAMES), len(CLASS_NAMES))


def _summarize_classes(confusion: np.ndarray) -> dict[str, object]:
    classes: dict[str, dict[str, float | int | None]] = {}
    matrix: dict[str, dict[str, int]] = {}
    for true_id, true_name in enumerate(CLASS_NAMES):
        tp = int(confusion[true_id, true_id])
        reference_pixels = int(confusion[true_id, :].sum())
        predicted_pixels = int(confusion[:, true_id].sum())
        union = reference_pixels + predicted_pixels - tp
        classes[true_name] = {
            "iou": tp / union if union else None,
            "precision": tp / predicted_pixels if predicted_pixels else None,
            "recall": tp / reference_pixels if reference_pixels else None,
            "reference_pixels": reference_pixels,
            "predicted_pixels": predicted_pixels,
        }
        matrix[true_name] = {
            predicted_name: int(confusion[true_id, predicted_id])
            for predicted_id, predicted_name in enumerate(CLASS_NAMES)
        }
    return {
        "classes": classes,
        "confusion_matrix_true_by_predicted": matrix,
    }


def _panel(
    original: Image.Image,
    reference: np.ndarray,
    old_prediction: np.ndarray,
    corrected_prediction: np.ndarray,
) -> Image.Image:
    width, height = original.size
    target = (max(320, width), max(256, height))
    scale = min(target[0] / width, target[1] / height)
    panel_size = (max(1, round(width * scale)), max(1, round(height * scale)))

    def resize(array: np.ndarray) -> np.ndarray:
        resized = cv2.resize(
            array.astype(np.uint8),
            panel_size,
            interpolation=cv2.INTER_NEAREST,
        )
        return resized

    original = original.resize(panel_size, Image.Resampling.BILINEAR)
    reference_rgb = np.zeros((*reference.shape, 3), dtype=np.uint8)
    reference_rgb[reference == 0] = (0, 0, 0)
    reference_rgb[reference == 1] = (239, 83, 80)
    reference_rgb[reference == 2] = (56, 214, 139)
    reference_rgb[reference == 3] = (255, 193, 7)
    reference_resized = cv2.resize(
        reference_rgb,
        panel_size,
        interpolation=cv2.INTER_NEAREST,
    )
    reference_image = Image.fromarray(reference_resized)
    old_mask = Image.fromarray(
        np.where(resize(old_prediction) > 0, 255, 0).astype(np.uint8)
    ).convert("RGB")
    old_overlay = np.asarray(original).copy()
    old_overlay[np.asarray(old_mask.convert("L")) > 127] = (56, 214, 139)
    corrected_mask = Image.fromarray(
        np.where(resize(corrected_prediction) > 0, 255, 0).astype(np.uint8)
    ).convert("RGB")
    corrected_overlay = np.asarray(original).copy()
    corrected_overlay[np.asarray(corrected_mask.convert("L")) > 127] = (56, 214, 139)

    canvas = Image.new("RGB", (panel_size[0] * 4, panel_size[1] + 30), "white")
    panels = (
        ("Original", original),
        ("Máscara verdadeira", reference_image.resize(panel_size)),
        ("Predição anterior", Image.fromarray(old_overlay)),
        ("Predição corrigida", Image.fromarray(corrected_overlay)),
    )
    draw = ImageDraw.Draw(canvas)
    for index, (title, panel) in enumerate(panels):
        x = index * panel_size[0]
        canvas.paste(panel, (x, 30))
        draw.text((x + 8, 8), title, fill=(20, 20, 20))
    return canvas


def compare_checkpoints(
    baseline_path: Path,
    candidate_path: Path,
    dataset_root: Path,
    output_directory: Path,
    seed: int = 42,
) -> dict[str, object]:
    image_ids = validate_voc_dataset(dataset_root)
    splits = split_by_source(image_ids, seed=seed)
    baseline, baseline_device, baseline_size = load_segmentation_model(
        baseline_path.resolve()
    )
    candidate, candidate_device, candidate_size = load_segmentation_model(
        candidate_path.resolve()
    )
    if baseline_size != candidate_size:
        raise ValueError("Os checkpoints têm entradas de resolução diferentes.")

    old_aggregate: dict[str, int] = {}
    exact_baseline_aggregate: dict[str, int] = {}
    corrected_aggregate: dict[str, int] = {}
    old_class_confusion = np.zeros(
        (len(CLASS_NAMES), len(CLASS_NAMES)),
        dtype=np.int64,
    )
    exact_baseline_class_confusion = np.zeros_like(old_class_confusion)
    corrected_class_confusion = np.zeros_like(old_class_confusion)
    family_aggregates: dict[str, dict[str, dict[str, int]]] = defaultdict(
        lambda: {"old": {}, "exact_baseline": {}, "corrected": {}}
    )
    family_class_confusions: dict[str, dict[str, np.ndarray]] = defaultdict(
        lambda: {
            "old": np.zeros_like(old_class_confusion),
            "exact_baseline": np.zeros_like(old_class_confusion),
            "corrected": np.zeros_like(old_class_confusion),
        }
    )

    output_directory.mkdir(parents=True, exist_ok=True)
    selected_samples: set[str] = set()
    family_first: dict[str, str] = {}
    for image_id in splits.test:
        family = image_id[:4]
        family_first.setdefault(family, image_id)
    selected_samples.update(family_first.values())
    sample_count = 0
    for image_id in splits.test:
        with Image.open(dataset_root / "JPEGImages" / f"{image_id}.jpg") as source:
            original = source.convert("RGB")
        with Image.open(dataset_root / "SegmentationClass" / f"{image_id}.png") as mask:
            reference = mask_to_labels(mask)

        old_probability = _preserved_old_probability(
            original, baseline, baseline_device, baseline_size
        )
        corrected_probability = _exact_candidate_probability(
            original, candidate, candidate_device, candidate_size
        )
        exact_baseline_probability = _exact_candidate_probability(
            original, baseline, baseline_device, baseline_size
        )
        old_binary = (old_probability >= 0.5).astype(np.uint8)
        corrected_binary = (corrected_probability >= 0.5).astype(np.uint8)
        exact_baseline_binary = (
            exact_baseline_probability >= 0.5
        ).astype(np.uint8)
        reference_binary = ((reference == 1) | (reference == 2)).astype(np.uint8)

        _add_binary(old_aggregate, old_binary, reference_binary)
        _add_binary(
            exact_baseline_aggregate,
            exact_baseline_binary,
            reference_binary,
        )
        _add_binary(corrected_aggregate, corrected_binary, reference_binary)
        family = image_id[:4]
        _add_binary(family_aggregates[family]["old"], old_binary, reference_binary)
        _add_binary(
            family_aggregates[family]["exact_baseline"],
            exact_baseline_binary,
            reference_binary,
        )
        _add_binary(
            family_aggregates[family]["corrected"],
            corrected_binary,
            reference_binary,
        )

        old_class_map = _preserved_old_class_map(
            original, baseline, baseline_device, baseline_size
        )
        corrected_class_map = _exact_candidate_class_map(
            original, candidate, candidate_device, candidate_size
        )
        exact_baseline_class_map = _exact_candidate_class_map(
            original, baseline, baseline_device, baseline_size
        )
        old_confusion = _class_counts(old_class_map, reference)
        corrected_confusion = _class_counts(corrected_class_map, reference)
        exact_baseline_confusion = _class_counts(
            exact_baseline_class_map,
            reference,
        )
        old_class_confusion += old_confusion
        corrected_class_confusion += corrected_confusion
        exact_baseline_class_confusion += exact_baseline_confusion
        family_class_confusions[family]["old"] += old_confusion
        family_class_confusions[family]["exact_baseline"] += (
            exact_baseline_confusion
        )
        family_class_confusions[family]["corrected"] += corrected_confusion

        if image_id in selected_samples:
            panel = _panel(original, reference, old_binary, corrected_binary)
            panel.save(output_directory / f"{image_id}_before_after.png")
        sample_count += 1

    report: dict[str, object] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "test_images": len(splits.test),
        "test_families": sorted({image_id[:4] for image_id in splits.test}),
        "baseline": {
            "path": str(baseline_path.resolve()),
            "binary": _binary_metrics(old_aggregate),
            "classes": _summarize_classes(old_class_confusion),
        },
        "candidate": {
            "path": str(candidate_path.resolve()),
            "binary": _binary_metrics(corrected_aggregate),
            "classes": _summarize_classes(corrected_class_confusion),
        },
        "baseline_exact_preprocessing": {
            "binary": _binary_metrics(exact_baseline_aggregate),
            "classes": _summarize_classes(exact_baseline_class_confusion),
        },
        "families": {},
        "limitations": [
            "A comparação usa apenas o domínio experimental existente em fundo azul.",
            "Não substitui validação em fotos reais de campo.",
            "O mapa por classe binário agrupa grão quebrado e intacto; a matriz de classes é baseada no argmax da referência.",
        ],
    }
    for family in sorted(family_aggregates):
        report["families"][family] = {  # type: ignore[index]
            "baseline_binary": _binary_metrics(
                family_aggregates[family]["old"]
            ),
            "candidate_binary": _binary_metrics(
                family_aggregates[family]["corrected"]
            ),
            "baseline_exact_preprocessing_binary": _binary_metrics(
                family_aggregates[family]["exact_baseline"]
            ),
            "baseline_classes": _summarize_classes(
                family_class_confusions[family]["old"]
            ),
            "candidate_classes": _summarize_classes(
                family_class_confusions[family]["corrected"]
            ),
            "baseline_exact_preprocessing_classes": _summarize_classes(
                family_class_confusions[family]["exact_baseline"]
            ),
        }

    (output_directory / "comparison.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return report


def _parse_args(arguments: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument(
        "--data",
        type=Path,
        default=PROJECT_ROOT
        / "Mechanical-harvest Soybean Images Dataset"
        / "VOC2007",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT
        / "datasets"
        / "field_validation"
        / "results"
        / "checkpoint-comparison",
    )
    return parser.parse_args(arguments)


def main() -> None:
    options = _parse_args()
    report = compare_checkpoints(
        options.baseline,
        options.candidate,
        options.data,
        options.output,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
