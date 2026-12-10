from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Sampler

from app.core.config import PROJECT_ROOT
from app.experiments.compare_segmentation_checkpoints import compare_checkpoints
from app.ml.segmentation_dataset import (
    CLASS_NAMES,
    SoybeanSegmentationDataset,
    mask_to_labels,
    split_by_source,
    validate_voc_dataset,
)
from app.ml.segmentation_inference import (
    load_segmentation_model,
    predict_grain_probability,
)
from app.ml.segmentation_model import SmallSoybeanUNet
from app.ml.train_segmentation import _class_weights, _evaluate, _train_epoch, _loader
from app.services import automatic_segmentation_service as production


GRAIN_PROBABILITY_THRESHOLD = 0.5
STOVER_VALIDATION_FAMILY = "5003"
STOVER_IMAGE_MASK_COLOR = (56, 214, 139)
GRAIN_CLASS_IDS = (1, 2)
CLASS_RECALL_TOLERANCE = 0.05
CLASS_IOU_TOLERANCE = 0.05
MINIMUM_STOVER_FP_RELATIVE_REDUCTION = 0.5


def _aspect_preserving_size(
    width: int,
    height: int,
    target_width: int,
    target_height: int,
) -> tuple[int, int]:
    scale = min(target_width / width, target_height / height)
    return max(1, round(width * scale)), max(1, round(height * scale))


class BalancedMixedBatchSampler(Sampler[list[int]]):
    def __init__(
        self,
        positive_count: int,
        negative_count: int,
        batch_size: int,
        seed: int,
    ) -> None:
        if positive_count < 1 or negative_count < 1 or batch_size < 2:
            raise ValueError("Both datasets and the batch size must be positive.")
        if math.ceil(positive_count / negative_count) > batch_size - 1:
            raise ValueError(
                "Each batch cannot include all positive samples with one "
                "negative and the requested batch size."
            )
        self.positive_count = positive_count
        self.negative_count = negative_count
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self) -> Iterator[list[int]]:
        rng = random.Random(self.seed + self.epoch)
        positives = list(range(self.positive_count))
        rng.shuffle(positives)
        negative_indices = list(range(self.negative_count))
        rng.shuffle(negative_indices)
        batches: list[list[int]] = [[] for _ in range(self.negative_count)]
        for index, positive_index in enumerate(positives):
            batches[index % self.negative_count].append(positive_index)

        for batch, negative_index in zip(batches, negative_indices):
            while len(batch) < self.batch_size - 1:
                extra_index = rng.randrange(self.positive_count)
                if extra_index not in batch:
                    batch.append(extra_index)
            batch.append(self.positive_count + negative_index)
            rng.shuffle(batch)
            yield batch

    def __len__(self) -> int:
        return self.negative_count


class StoverNegativeDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(
        self,
        image_directory: Path,
        mask_directory: Path,
        image_ids: Sequence[str],
        image_size: int,
    ) -> None:
        self.image_directory = image_directory
        self.mask_directory = mask_directory
        self.image_ids = list(image_ids)
        self.image_size = image_size
        self.target_height = round(image_size * 0.8)

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image_id = self.image_ids[index]
        with Image.open(self.image_directory / f"{image_id}.jpg") as source:
            image = source.convert("RGB")
        with Image.open(self.mask_directory / f"{image_id}.png") as source:
            labels = mask_to_labels(source)

        resized_size = _aspect_preserving_size(
            image.width,
            image.height,
            self.image_size,
            self.target_height,
        )
        image = image.resize(resized_size, Image.Resampling.BILINEAR)
        resized_labels = Image.fromarray(labels, mode="L").resize(
            resized_size,
            Image.Resampling.NEAREST,
        )
        image_pixels = np.asarray(image, dtype=np.uint8)
        pad_color = tuple(
            int(round(float(image_pixels[:, :, channel].mean())))
            for channel in range(3)
        )
        canvas = Image.new(
            "RGB",
            (self.image_size, self.target_height),
            color=pad_color,
        )
        label_canvas = Image.new(
            "L",
            (self.image_size, self.target_height),
            color=0,
        )
        offset = (
            (self.image_size - resized_size[0]) // 2,
            (self.target_height - resized_size[1]) // 2,
        )
        canvas.paste(image, offset)
        label_canvas.paste(resized_labels, offset)
        image_array = np.asarray(canvas, dtype=np.float32) / 255
        image_array = np.transpose(image_array, (2, 0, 1)).copy()
        label_array = np.asarray(label_canvas, dtype=np.int64).copy()
        return torch.from_numpy(image_array), torch.from_numpy(label_array)


def _sha256_file(path: Path) -> bytes:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.digest()


def _fingerprint(directory: Path) -> dict[str, int | str]:
    digest = hashlib.sha256()
    paths = sorted(path for path in directory.rglob("*") if path.is_file())
    for path in paths:
        relative = path.relative_to(directory).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(4, "big"))
        digest.update(relative)
        digest.update(_sha256_file(path))
    return {"file_count": len(paths), "sha256": digest.hexdigest()}


def _validate_and_split_stover(
    staging_root: Path,
    manifest_path: Path,
    review_path: Path,
) -> tuple[list[str], list[str], dict[str, list[str]]]:
    rows = [
        json.loads(line)
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    review = json.loads(review_path.read_text(encoding="utf-8"))
    approved = {
        image_id
        for image_id, item in review["items"].items()
        if item.get("status") == "approved"
    }
    manifest_ids = {row["image_id"] for row in rows}
    image_ids = {
        path.stem for path in (staging_root / "JPEGImages").glob("*.jpg")
    }
    if not (
        len(approved) == len(manifest_ids) == len(image_ids) == 50
        and approved == manifest_ids == image_ids
    ):
        raise ValueError(
            "Expected exactly 50 approved images matching the Stover manifest."
        )
    for row in rows:
        if row.get("source_classes_present") != [0]:
            raise ValueError(
                f"Stover image {row['image_id']} is not soil-only."
            )
        mask_path = (
            staging_root / "SegmentationClass" / f"{row['image_id']}.png"
        )
        with Image.open(mask_path) as source_mask:
            if np.any(np.asarray(source_mask.convert("RGB"))):
                raise ValueError(
                    f"Approved Stover target mask is not all-background: "
                    f"{mask_path}"
                )

    groups: dict[str, list[str]] = {}
    for image_id in sorted(image_ids):
        groups.setdefault(image_id[:4], []).append(image_id)
    validation_ids = groups.get(STOVER_VALIDATION_FAMILY, [])
    if len(validation_ids) != 10:
        raise ValueError(
            "The selected source family must contain exactly 10 validation "
            f"images; found {len(validation_ids)}."
        )
    training_ids = sorted(image_ids - set(validation_ids))
    if len(training_ids) != 40:
        raise ValueError(
            f"Expected 40 Stover training images; found {len(training_ids)}."
        )
    training_groups = {image_id[:4] for image_id in training_ids}
    validation_groups = {image_id[:4] for image_id in validation_ids}
    if training_groups & validation_groups:
        raise RuntimeError("Stover source families overlap across the split.")
    return training_ids, sorted(validation_ids), groups


def _write_converted_masks(
    staging_root: Path,
    output_directory: Path,
    image_ids: Sequence[str],
    split_name: str,
) -> Path:
    mask_directory = output_directory / "derived_masks" / split_name
    mask_directory.mkdir(parents=True, exist_ok=True)
    for image_id in image_ids:
        image_path = staging_root / "JPEGImages" / f"{image_id}.jpg"
        with Image.open(image_path) as source_image:
            image_size = source_image.size
        converted = Image.new("RGB", image_size, (0, 0, 0))
        converted.save(mask_directory / f"{image_id}.png", optimize=True)
    return mask_directory


def _stover_binary_metrics(
    model: SmallSoybeanUNet,
    device: torch.device,
    image_size: int,
    image_directory: Path,
    image_ids: Sequence[str],
    threshold: float = GRAIN_PROBABILITY_THRESHOLD,
) -> dict[str, object]:
    per_image: list[dict[str, int | float | str]] = []
    total_pixels = 0
    total_false_positives = 0
    for image_id in image_ids:
        with Image.open(image_directory / f"{image_id}.jpg") as source:
            image = source.convert("RGB")
        probability = predict_grain_probability(
            image,
            model,
            device,
            image_size,
        )
        predicted = probability >= threshold
        false_positives = int(predicted.sum())
        pixel_count = int(predicted.size)
        total_pixels += pixel_count
        total_false_positives += false_positives
        per_image.append(
            {
                "image_id": image_id,
                "width": image.width,
                "height": image.height,
                "false_positive_pixels": false_positives,
                "total_pixels": pixel_count,
                "false_positive_pixel_ratio": false_positives / pixel_count,
                "false_positive_pixel_percent": (
                    false_positives / pixel_count * 100
                ),
            }
        )
    return {
        "threshold": threshold,
        "images": len(image_ids),
        "total_pixels": total_pixels,
        "false_positive_pixels": total_false_positives,
        "false_positive_pixel_ratio": (
            total_false_positives / total_pixels if total_pixels else 0.0
        ),
        "false_positive_pixel_percent": (
            total_false_positives / total_pixels * 100 if total_pixels else 0.0
        ),
        "per_image": per_image,
    }


def _overlay(image: Image.Image, binary_mask: np.ndarray) -> Image.Image:
    overlay_pixels = np.zeros((*binary_mask.shape, 4), dtype=np.uint8)
    overlay_pixels[binary_mask] = (*STOVER_IMAGE_MASK_COLOR, 128)
    return Image.alpha_composite(
        image.convert("RGBA"),
        Image.fromarray(overlay_pixels, mode="RGBA"),
    ).convert("RGB")


def _write_stover_comparison(
    image_ids: Sequence[str],
    staging_root: Path,
    baseline: SmallSoybeanUNet,
    candidate: SmallSoybeanUNet,
    device: torch.device,
    image_size: int,
    output_directory: Path,
) -> None:
    mask_directory = output_directory / "stover_predictions"
    baseline_directory = mask_directory / "baseline"
    candidate_directory = mask_directory / "candidate"
    baseline_directory.mkdir(parents=True, exist_ok=True)
    candidate_directory.mkdir(parents=True, exist_ok=True)
    tile = 200
    label_height = 30
    columns = 5
    margin = 14
    header_height = 62
    panel_width = tile + 12
    panel_height = tile + label_height
    sheet = Image.new(
        "RGB",
        (
            margin * 2 + columns * panel_width,
            header_height + margin + len(image_ids) * (panel_height + 8),
        ),
        "white",
    )
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=15)
    draw.text(
        (margin, 10),
        "Stover validation: original, baseline/candidate masks and overlays",
        fill=(20, 20, 20),
        font=font,
    )
    titles = (
        "ORIGINAL",
        "BASELINE MASK",
        "CANDIDATE MASK",
        "BASELINE OVERLAY",
        "CANDIDATE OVERLAY",
    )
    for column, title in enumerate(titles):
        draw.text(
            (margin + column * panel_width, 38),
            title,
            fill=(20, 20, 20),
            font=font,
        )

    for row_index, image_id in enumerate(image_ids):
        source_path = staging_root / "JPEGImages" / f"{image_id}.jpg"
        with Image.open(source_path) as source:
            image = source.convert("RGB")
        baseline_probability = predict_grain_probability(
            image, baseline, device, image_size
        )
        candidate_probability = predict_grain_probability(
            image, candidate, device, image_size
        )
        baseline_mask = baseline_probability >= GRAIN_PROBABILITY_THRESHOLD
        candidate_mask = candidate_probability >= GRAIN_PROBABILITY_THRESHOLD
        Image.fromarray((baseline_mask * 255).astype(np.uint8)).save(
            baseline_directory / f"{image_id}.png",
            optimize=True,
        )
        Image.fromarray((candidate_mask * 255).astype(np.uint8)).save(
            candidate_directory / f"{image_id}.png",
            optimize=True,
        )
        baseline_count = int(baseline_mask.sum())
        candidate_count = int(candidate_mask.sum())
        panels = (
            image,
            Image.fromarray((baseline_mask * 255).astype(np.uint8)).convert(
                "RGB"
            ),
            Image.fromarray((candidate_mask * 255).astype(np.uint8)).convert(
                "RGB"
            ),
            _overlay(image, baseline_mask),
            _overlay(image, candidate_mask),
        )
        y = header_height + margin + row_index * (panel_height + 8)
        draw.text(
            (margin, y),
            f"{image_id}: FP {baseline_count:,} -> {candidate_count:,}",
            fill=(140, 20, 20),
            font=font,
        )
        for column, panel in enumerate(panels):
            resized = panel.resize((tile, tile), Image.Resampling.LANCZOS)
            sheet.paste(
                resized,
                (
                    margin + column * panel_width,
                    y + label_height,
                ),
            )
    sheet.save(output_directory / "stover_validation_comparison.jpg", quality=92)


def _add_dice_to_class_metrics(
    comparison: dict[str, object],
) -> None:
    for model_key in ("baseline_exact_preprocessing", "candidate"):
        model_report = comparison[model_key]
        class_report = model_report["classes"]
        for metrics in class_report["classes"].values():
            iou = metrics["iou"]
            metrics["dice"] = (
                2 * iou / (1 + iou) if iou is not None else None
            )


def _write_stover_csv(
    path: Path,
    baseline: dict[str, object],
    candidate: dict[str, object],
) -> None:
    baseline_rows = {
        row["image_id"]: row for row in baseline["per_image"]
    }
    candidate_rows = {
        row["image_id"]: row for row in candidate["per_image"]
    }
    fields = (
        "image_id",
        "baseline_false_positive_pixels",
        "baseline_false_positive_pixel_percent",
        "candidate_false_positive_pixels",
        "candidate_false_positive_pixel_percent",
        "pixel_count",
    )
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for image_id in sorted(baseline_rows):
            old = baseline_rows[image_id]
            new = candidate_rows[image_id]
            writer.writerow(
                {
                    "image_id": image_id,
                    "baseline_false_positive_pixels": old[
                        "false_positive_pixels"
                    ],
                    "baseline_false_positive_pixel_percent": old[
                        "false_positive_pixel_percent"
                    ],
                    "candidate_false_positive_pixels": new[
                        "false_positive_pixels"
                    ],
                    "candidate_false_positive_pixel_percent": new[
                        "false_positive_pixel_percent"
                    ],
                    "pixel_count": old["total_pixels"],
                }
            )


def _run(
    epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
    output_root: Path,
) -> Path:
    negative_fraction = 1 / batch_size if batch_size else 0
    if (
        epochs < 1
        or batch_size < 15
        or batch_size > 20
        or not 0.05 <= negative_fraction <= 0.10
        or learning_rate <= 0
        or seed < 0
    ):
        raise ValueError("Invalid training configuration.")
    original_root = (
        PROJECT_ROOT
        / "Mechanical-harvest Soybean Images Dataset"
        / "VOC2007"
    )
    stover_root = (
        PROJECT_ROOT
        / "datasets"
        / "external"
        / "stover_moqpa_staging"
    )
    stover_dataset_root = stover_root / "VOC2007"
    production_checkpoint = (
        PROJECT_ROOT / "models" / "production" / "soybean_unet_4class.pt"
    ).resolve()
    configured_checkpoint = production._resolve_model_path()
    if configured_checkpoint != production_checkpoint:
        raise RuntimeError(
            "Configured segmentation checkpoint is not the production "
            f"checkpoint: {configured_checkpoint}"
        )

    original_ids = validate_voc_dataset(original_root)
    original_splits = split_by_source(original_ids, seed=seed)
    original_groups = {
        name: sorted({image_id[:4] for image_id in image_ids})
        for name, image_ids in zip(
            ("train", "val", "test"),
            original_splits,
        )
    }
    original_group_sets = [
        set(original_groups[name]) for name in ("train", "val", "test")
    ]
    if any(
        original_group_sets[left] & original_group_sets[right]
        for left, right in ((0, 1), (0, 2), (1, 2))
    ):
        raise RuntimeError("Original source groups leak between data splits.")

    stover_train_ids, stover_val_ids, stover_groups = (
        _validate_and_split_stover(
            stover_dataset_root,
            stover_root / "integration_manifest.jsonl",
            stover_root / "review_manifest.json",
        )
    )
    checkpoint_before = _sha256_file(production_checkpoint).hex()
    source_directories = {
        "original_images": original_root / "JPEGImages",
        "original_masks": original_root / "SegmentationClass",
        "stover_staged_images": stover_dataset_root / "JPEGImages",
        "stover_staged_masks": stover_dataset_root / "SegmentationClass",
        "stover_source_images": (
            PROJECT_ROOT / "datasets" / "external" / "stover_extracted" / "image_data"
        ),
        "stover_source_masks": (
            PROJECT_ROOT / "datasets" / "external" / "stover_extracted" / "label_data"
        ),
    }
    fingerprints_before = {
        name: _fingerprint(directory)
        for name, directory in source_directories.items()
    }
    if (
        fingerprints_before["original_images"]["file_count"] != 800
        or fingerprints_before["original_masks"]["file_count"] != 800
        or fingerprints_before["stover_staged_images"]["file_count"] != 50
        or fingerprints_before["stover_staged_masks"]["file_count"] != 50
        or fingerprints_before["stover_source_images"]["file_count"] != 5000
        or fingerprints_before["stover_source_masks"]["file_count"] != 5000
    ):
        raise RuntimeError(
            "Source image/mask counts differ from the expected preserved data."
        )

    output_root.mkdir(parents=True, exist_ok=True)
    run_directory = output_root / (
        "stover-finetune-"
        f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}"
    )
    run_directory.mkdir(parents=True, exist_ok=False)
    derived_train_masks = _write_converted_masks(
        stover_dataset_root,
        run_directory,
        stover_train_ids,
        "train",
    )
    derived_val_masks = _write_converted_masks(
        stover_dataset_root,
        run_directory,
        stover_val_ids,
        "validation",
    )
    (run_directory / "data_splits.json").write_text(
        json.dumps(
            {
                "seed": seed,
                "original": {
                    "train_ids": original_splits.train,
                    "validation_ids": original_splits.val,
                    "test_ids": original_splits.test,
                    "source_groups": original_groups,
                },
                "stover": {
                    "train_ids": stover_train_ids,
                    "validation_ids": stover_val_ids,
                    "source_groups_by_first_four_id_digits": stover_groups,
                    "held_out_source_family": STOVER_VALIDATION_FAMILY,
                },
                "stover_derived_masks": {
                    "training_directory": str(derived_train_masks),
                    "validation_directory": str(derived_val_masks),
                    "conversion": "All approved soil-only pixels mapped to MOQPA class 0 (fundo).",
                },
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    baseline_model, device, image_size = load_segmentation_model(
        production_checkpoint
    )
    if image_size != 320:
        raise ValueError(
            f"Production image size changed from expected 320 to {image_size}."
        )
    baseline_model.eval()
    baseline_stover = _stover_binary_metrics(
        baseline_model,
        device,
        image_size,
        stover_dataset_root / "JPEGImages",
        stover_val_ids,
    )
    original_train_dataset = SoybeanSegmentationDataset(
        original_root,
        original_splits.train,
        image_size,
        augment=True,
        seed=seed,
    )
    original_val_dataset = SoybeanSegmentationDataset(
        original_root,
        original_splits.val,
        image_size,
    )
    stover_train_dataset = StoverNegativeDataset(
        stover_dataset_root / "JPEGImages",
        derived_train_masks,
        stover_train_ids,
        image_size,
    )
    combined_train_dataset: Dataset = ConcatDataset(
        (original_train_dataset, stover_train_dataset)
    )
    batch_sampler = BalancedMixedBatchSampler(
        len(original_train_dataset),
        len(stover_train_dataset),
        batch_size,
        seed,
    )
    train_loader = DataLoader(
        combined_train_dataset,
        batch_sampler=batch_sampler,
        num_workers=0,
    )
    val_loader = _loader(
        original_val_dataset,
        batch_size,
        False,
        seed,
    )
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = SmallSoybeanUNet().to(device)
    checkpoint = torch.load(
        production_checkpoint,
        map_location="cpu",
        weights_only=True,
    )
    if (
        not isinstance(checkpoint, dict)
        or tuple(checkpoint.get("class_names", ())) != CLASS_NAMES
        or not isinstance(checkpoint.get("model_state_dict"), dict)
    ):
        raise ValueError("Production checkpoint is invalid for this model.")
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    criterion = torch.nn.CrossEntropyLoss(
        weight=_class_weights(
            train_loader,
            len(CLASS_NAMES),
            device,
        )
    )
    candidate_checkpoint = run_directory / "candidate_best.pt"
    history: list[dict[str, int | float]] = []
    best_score = float("-inf")
    best_epoch = 0
    baseline_val_metrics = _evaluate(baseline_model, val_loader, device)
    for epoch in range(1, epochs + 1):
        batch_sampler.set_epoch(epoch)
        train_loss = _train_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
        )
        original_val_metrics = _evaluate(model, val_loader, device)
        stover_val_metrics = _stover_binary_metrics(
            model,
            device,
            image_size,
            stover_dataset_root / "JPEGImages",
            stover_val_ids,
        )
        grain_ious = original_val_metrics["iou_by_class"]
        mean_grain_iou = float(
            np.mean(
                [
                    float(grain_ious[CLASS_NAMES[class_id]])
                    for class_id in GRAIN_CLASS_IDS
                    if grain_ious[CLASS_NAMES[class_id]] is not None
                ]
            )
        )
        stover_specificity = (
            1.0 - float(stover_val_metrics["false_positive_pixel_ratio"])
        )
        selection_score = 0.5 * mean_grain_iou + 0.5 * stover_specificity
        history.append(
            {
                "epoch": epoch,
                "training_loss": train_loss,
                "original_validation_mean_grain_iou": mean_grain_iou,
                "stover_validation_false_positive_pixel_ratio": float(
                    stover_val_metrics["false_positive_pixel_ratio"]
                ),
                "selection_score": selection_score,
            }
        )
        print(
            f"epoch={epoch}/{epochs} loss={train_loss:.4f} "
            f"original_val_grain_mIoU={mean_grain_iou:.4f} "
            "stover_val_fp="
            f"{float(stover_val_metrics['false_positive_pixel_percent']):.2f}%"
        )
        if selection_score > best_score:
            best_score = selection_score
            best_epoch = epoch
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_names": CLASS_NAMES,
                    "image_size": image_size,
                    "seed": seed,
                    "initial_checkpoint": str(production_checkpoint),
                    "initial_checkpoint_sha256": checkpoint_before,
                    "candidate_type": "experimental_stover_negative_finetune",
                    "best_epoch": best_epoch,
                    "validation_selection_score": best_score,
                    "source_groups": {
                        "original": original_groups,
                        "stover_by_first_four_id_digits": stover_groups,
                    },
                    "stover_train_ids": stover_train_ids,
                    "stover_validation_ids": stover_val_ids,
                    "stover_probability_threshold": (
                        GRAIN_PROBABILITY_THRESHOLD
                    ),
                    "stover_training_fraction_per_batch": (
                        negative_fraction
                    ),
                },
                candidate_checkpoint,
            )

    (run_directory / "training_history.json").write_text(
        json.dumps(history, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    selected = torch.load(
        candidate_checkpoint,
        map_location=device,
        weights_only=True,
    )
    model.load_state_dict(selected["model_state_dict"])
    model.eval()
    candidate_stover = _stover_binary_metrics(
        model,
        device,
        image_size,
        stover_dataset_root / "JPEGImages",
        stover_val_ids,
    )
    _write_stover_comparison(
        stover_val_ids,
        stover_dataset_root,
        baseline_model,
        model,
        device,
        image_size,
        run_directory,
    )
    _write_stover_csv(
        run_directory / "stover_validation_per_image.csv",
        baseline_stover,
        candidate_stover,
    )

    original_comparison_directory = run_directory / "original_test_comparison"
    comparison = compare_checkpoints(
        production_checkpoint,
        candidate_checkpoint,
        original_root,
        original_comparison_directory,
        seed,
    )
    _add_dice_to_class_metrics(comparison)
    (original_comparison_directory / "comparison.json").write_text(
        json.dumps(comparison, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    baseline_test_metrics = comparison["baseline_exact_preprocessing"]
    candidate_test_metrics = comparison["candidate"]
    baseline_grain_classes = baseline_test_metrics["classes"]["classes"]
    candidate_grain_classes = candidate_test_metrics["classes"]["classes"]
    class_deltas: dict[str, dict[str, float | None]] = {}
    for class_id in GRAIN_CLASS_IDS:
        class_name = CLASS_NAMES[class_id]
        class_deltas[class_name] = {}
        for metric in ("iou", "dice", "precision", "recall"):
            baseline_value = baseline_grain_classes[class_name][metric]
            candidate_value = candidate_grain_classes[class_name][metric]
            class_deltas[class_name][metric] = (
                candidate_value - baseline_value
                if baseline_value is not None and candidate_value is not None
                else None
            )

    stover_relative_reduction = (
        1.0
        - float(candidate_stover["false_positive_pixel_ratio"])
        / float(baseline_stover["false_positive_pixel_ratio"])
        if baseline_stover["false_positive_pixel_ratio"]
        else 0.0
    )
    grain_recalls_preserved = all(
        class_deltas[CLASS_NAMES[class_id]]["recall"] is not None
        and class_deltas[CLASS_NAMES[class_id]]["recall"]
        >= -CLASS_RECALL_TOLERANCE
        for class_id in GRAIN_CLASS_IDS
    )
    grain_ious_preserved = all(
        class_deltas[CLASS_NAMES[class_id]]["iou"] is not None
        and class_deltas[CLASS_NAMES[class_id]]["iou"] >= -CLASS_IOU_TOLERANCE
        for class_id in GRAIN_CLASS_IDS
    )
    substantial_stover_improvement = (
        stover_relative_reduction >= MINIMUM_STOVER_FP_RELATIVE_REDUCTION
    )
    screening_passed = (
        substantial_stover_improvement
        and grain_recalls_preserved
        and grain_ious_preserved
    )

    fingerprints_after = {
        name: _fingerprint(directory)
        for name, directory in source_directories.items()
    }
    checkpoint_after = _sha256_file(production_checkpoint).hex()
    if checkpoint_after != checkpoint_before:
        raise RuntimeError("The production checkpoint changed during fine-tuning.")
    if fingerprints_after != fingerprints_before:
        raise RuntimeError("An original image or mask changed during fine-tuning.")

    result: dict[str, object] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(candidate_checkpoint),
        "candidate_status": (
            "passed_preliminary_screening"
            if screening_passed
            else "not_approved_due_to_regression_or_insufficient_soil_improvement"
        ),
        "baseline_checkpoint": str(production_checkpoint),
        "baseline_checkpoint_sha256": checkpoint_before,
        "production_threshold": GRAIN_PROBABILITY_THRESHOLD,
        "training": {
            "epochs_requested": epochs,
            "selected_epoch": best_epoch,
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "optimizer": "AdamW",
            "loss": "CrossEntropyLoss with training-set class weights",
            "training_device": str(device),
            "original_images": {
                "train": len(original_splits.train),
                "validation": len(original_splits.val),
                "test": len(original_splits.test),
                "source_groups": original_groups,
            },
            "stover_negative_images": {
                "train": len(stover_train_ids),
                "validation": len(stover_val_ids),
                "train_source_families": sorted(
                    {image_id[:4] for image_id in stover_train_ids}
                ),
                "validation_source_family": STOVER_VALIDATION_FAMILY,
                "training_ids": stover_train_ids,
                "validation_ids": stover_val_ids,
                "converted_mask_class": "fundo (0)",
                "source_groups": stover_groups,
                "aspect_ratio": (
                    "Stover training/validation resize preserves aspect ratio "
                    "and centers into 320x256; original VOC preprocessing is unchanged."
                ),
            },
            "batch_mixture": {
                "original_samples_per_batch": batch_size - 1,
                "stover_negative_samples_per_batch": 1,
                "stover_negative_fraction_per_batch": (
                    negative_fraction
                ),
                "batches_per_epoch": len(stover_train_ids),
                "original_train_images_each_epoch": len(original_splits.train),
                "stover_train_images_each_epoch": len(stover_train_ids),
                "note": (
                    "Every Stover negative is used once per epoch; all original "
                    "training IDs appear at least once, with additional original "
                    f"samples to fill fixed {batch_size}-image batches."
                ),
            },
            "selection": {
                "score": "0.5 * original validation mean grain IoU + 0.5 * Stover validation specificity",
                "best_score": best_score,
                "original_validation": baseline_val_metrics,
            },
        },
        "stover_validation": {
            "reference": "All ten images are approved soil-only negatives.",
            "threshold": GRAIN_PROBABILITY_THRESHOLD,
            "baseline": baseline_stover,
            "candidate": candidate_stover,
            "relative_false_positive_reduction": stover_relative_reduction,
            "per_image_csv": str(
                run_directory / "stover_validation_per_image.csv"
            ),
            "comparison_montage": str(
                run_directory / "stover_validation_comparison.jpg"
            ),
        },
        "original_heldout_test": {
            "images": len(original_splits.test),
            "source_groups": original_groups["test"],
            "baseline": baseline_test_metrics,
            "candidate": candidate_test_metrics,
            "grain_class_deltas_candidate_minus_baseline": class_deltas,
            "visuals_directory": str(original_comparison_directory),
            "note": (
                "Per-class IoU/precision/recall use multiclass argmax; Dice is "
                "derived from the same one-vs-rest confusion matrix. Binary "
                "grain metrics use the unchanged 0.50 grouped-grain threshold."
            ),
        },
        "screening_criteria": {
            "minimum_relative_stover_fp_reduction": (
                MINIMUM_STOVER_FP_RELATIVE_REDUCTION
            ),
            "maximum_per_grain_class_iou_drop": CLASS_IOU_TOLERANCE,
            "maximum_per_grain_class_recall_drop": CLASS_RECALL_TOLERANCE,
            "substantial_stover_improvement_met": substantial_stover_improvement,
            "grain_class_iou_preserved": grain_ious_preserved,
            "grain_class_recall_preserved": grain_recalls_preserved,
            "passed": screening_passed,
            "production_checkpoint_replaced": False,
        },
        "integrity": {
            "production_checkpoint_unchanged": (
                checkpoint_before == checkpoint_after
            ),
            "source_directories_unchanged": (
                fingerprints_before == fingerprints_after
            ),
            "before": fingerprints_before,
            "after": fingerprints_after,
            "production_checkpoint_sha256_after": checkpoint_after,
        },
        "limitations": [
            "The ten-image Stover validation set is one first-four-ID-digit family; use an independent Stover source/archive set for a broader generalization claim.",
            "The original test remains source-group-disjoint from original train and validation.",
            "A preliminary screening pass is not approval for production deployment.",
        ],
    }
    (run_directory / "experiment_report.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Experimental checkpoint: {candidate_checkpoint}")
    print(
        "Stover false-positive pixels: "
        f"{baseline_stover['false_positive_pixel_percent']:.2f}% -> "
        f"{candidate_stover['false_positive_pixel_percent']:.2f}%"
    )
    print(f"Candidate screening passed: {screening_passed}")
    return candidate_checkpoint


def main(arguments: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Fine-tune a separate experimental checkpoint with approved "
            "Stover soil negatives."
        )
    )
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=0.0001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "models" / "runs" / "segmentation",
    )
    options = parser.parse_args(arguments)
    _run(
        options.epochs,
        options.batch_size,
        options.learning_rate,
        options.seed,
        options.output.resolve(),
    )


if __name__ == "__main__":
    main()
