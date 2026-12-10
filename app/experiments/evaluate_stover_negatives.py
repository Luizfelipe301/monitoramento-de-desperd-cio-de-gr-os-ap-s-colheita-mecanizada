from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import math
import statistics
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from app.core.config import PROJECT_ROOT
from app.ml.segmentation_inference import resize_model_input
from app.services import automatic_segmentation_service as production
from app.services.detection_service import _decode_image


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
        relative_path = path.relative_to(directory).as_posix().encode("utf-8")
        digest.update(len(relative_path).to_bytes(4, "big"))
        digest.update(relative_path)
        digest.update(_sha256_file(path))
    return {"file_count": len(paths), "sha256": digest.hexdigest()}


def _grain_subtypes(
    image: Image.Image,
    model: torch.nn.Module,
    device: torch.device,
    image_size: int,
    production_mask: np.ndarray,
) -> tuple[int, int]:
    model_image = resize_model_input(image, image_size)
    pixels = np.asarray(model_image, dtype=np.float32) / 255
    model_input = torch.from_numpy(np.transpose(pixels, (2, 0, 1)).copy())
    model_input = model_input.unsqueeze(0).to(device)
    with torch.inference_mode():
        probabilities = torch.softmax(model(model_input), dim=1)[0].cpu().numpy()

    restored = np.stack(
        [
            cv2.resize(
                probabilities[class_id],
                image.size,
                interpolation=cv2.INTER_LINEAR,
            )
            for class_id in (1, 2)
        ]
    )
    # Production decides grain/background using the sum of both class scores.
    # This assigns a subtype only after that unchanged binary decision.
    subtype = np.argmax(restored, axis=0)
    broken = int(np.count_nonzero(production_mask & (subtype == 0)))
    intact = int(np.count_nonzero(production_mask & (subtype == 1)))
    return broken, intact


def _write_comparison_sheets(
    records: list[dict[str, object]],
    staging: Path,
    report: Path,
) -> None:
    prediction_directory = report / "predictions"
    overlay_directory = report / "overlays"
    font = ImageFont.load_default(size=16)
    tile = 224
    label_height = 30
    panel_width = tile + 12
    panel_height = tile + label_height
    margin = 16
    header_height = 74

    for start in range(0, len(records), 10):
        batch = records[start : start + 10]
        sheet = Image.new(
            "RGB",
            (
                margin * 2 + panel_width * 3,
                header_height + margin + len(batch) * (panel_height + 8),
            ),
            "white",
        )
        draw = ImageDraw.Draw(sheet)
        draw.text(
            (margin, 12),
            f"Stover soil negatives - ranks {start + 1}-{start + len(batch)}",
            fill=(30, 30, 30),
            font=font,
        )
        draw.text(
            (margin, 38),
            "Original | production mask | production overlay; green = predicted grain",
            fill=(50, 50, 50),
            font=font,
        )
        for column, title in enumerate(("ORIGINAL", "PREDICTION", "OVERLAY")):
            draw.text(
                (margin + column * panel_width, header_height - 8),
                title,
                fill=(0, 0, 0),
                font=font,
            )

        for row_index, record in enumerate(batch):
            image_id = str(record["image_id"])
            y = header_height + margin + row_index * (panel_height + 8)
            with Image.open(staging / "JPEGImages" / f"{image_id}.jpg") as source:
                original = source.convert("RGB").resize(
                    (tile, tile), Image.Resampling.LANCZOS
                )
            with Image.open(prediction_directory / f"{image_id}.png") as source:
                prediction = source.convert("RGB").resize(
                    (tile, tile), Image.Resampling.NEAREST
                )
            with Image.open(overlay_directory / f"{image_id}.jpg") as source:
                overlay = source.convert("RGB").resize(
                    (tile, tile), Image.Resampling.LANCZOS
                )
            for column, panel in enumerate((original, prediction, overlay)):
                sheet.paste(
                    panel,
                    (margin + column * panel_width, y + label_height),
                )
            false_positives = int(record["false_positive_grain_pixels"])
            pixel_percent = float(record["false_positive_pixel_percent"])
            draw.text(
                (margin, y),
                f"#{start + row_index + 1} {image_id} - FP "
                f"{false_positives:,} ({pixel_percent:.2f}%)",
                fill=(160, 20, 20) if false_positives else (30, 100, 30),
                font=font,
            )
        sheet.save(
            report / f"comparison_ranks_{start + 1:02d}_"
            f"{start + len(batch):02d}.jpg",
            quality=91,
            optimize=True,
        )

    tile = 120
    label_height = 23
    panel_width = tile + 8
    panel_height = tile + label_height
    margin = 16
    header_height = 74
    sheet = Image.new(
        "RGB",
        (
            margin * 2 + panel_width * 3,
            header_height + margin + len(records) * (panel_height + 4),
        ),
        "white",
    )
    draw = ImageDraw.Draw(sheet)
    small_font = ImageFont.load_default(size=12)
    draw.text(
        (margin, 12),
        "All 50 approved Stover negatives - ranked by false-positive pixels",
        fill=(30, 30, 30),
        font=small_font,
    )
    draw.text(
        (margin, 34),
        "Each row: original | predicted mask | overlay. Green = predicted grain.",
        fill=(50, 50, 50),
        font=small_font,
    )
    for column, title in enumerate(("ORIGINAL", "PREDICTION", "OVERLAY")):
        draw.text(
            (margin + column * panel_width, 64),
            title,
            fill=(0, 0, 0),
            font=small_font,
        )
    for row_index, record in enumerate(records):
        image_id = str(record["image_id"])
        y = header_height + margin + row_index * (panel_height + 4)
        with Image.open(staging / "JPEGImages" / f"{image_id}.jpg") as source:
            original = source.convert("RGB").resize(
                (tile, tile), Image.Resampling.LANCZOS
            )
        with Image.open(prediction_directory / f"{image_id}.png") as source:
            prediction = source.convert("RGB").resize(
                (tile, tile), Image.Resampling.NEAREST
            )
        with Image.open(overlay_directory / f"{image_id}.jpg") as source:
            overlay = source.convert("RGB").resize(
                (tile, tile), Image.Resampling.LANCZOS
            )
        for column, panel in enumerate((original, prediction, overlay)):
            sheet.paste(
                panel,
                (margin + column * panel_width, y + label_height),
            )
        false_positives = int(record["false_positive_grain_pixels"])
        draw.text(
            (margin, y),
            f"#{row_index + 1} {image_id}: {false_positives:,} FP",
            fill=(160, 20, 20) if false_positives else (30, 100, 30),
            font=small_font,
        )
    sheet.save(report / "all_50_ranked_montage.jpg", quality=88, optimize=True)


def run_evaluation(report: Path) -> dict[str, object]:
    staging_root = PROJECT_ROOT / "datasets" / "external" / "stover_moqpa_staging"
    staging = staging_root / "VOC2007"
    original = (
        PROJECT_ROOT
        / "Mechanical-harvest Soybean Images Dataset"
        / "VOC2007"
    )
    review_path = staging_root / "review_manifest.json"
    integration_path = staging_root / "integration_manifest.jsonl"

    checkpoint = production._resolve_model_path()
    expected_checkpoint = (
        PROJECT_ROOT / "models" / "production" / "soybean_unet_4class.pt"
    ).resolve()
    if checkpoint != expected_checkpoint:
        raise RuntimeError(
            "The configured checkpoint is not the expected production checkpoint: "
            f"{checkpoint}"
        )
    checkpoint_before = _sha256_file(checkpoint).hex()
    source_directories = {
        "original_800_images": original / "JPEGImages",
        "original_800_masks": original / "SegmentationClass",
        "stover_50_images": staging / "JPEGImages",
        "stover_50_masks": staging / "SegmentationClass",
    }
    baseline = {
        name: _fingerprint(directory)
        for name, directory in source_directories.items()
    }
    if (
        baseline["original_800_images"]["file_count"] != 800
        or baseline["original_800_masks"]["file_count"] != 800
    ):
        raise RuntimeError(f"Expected 800 original images and masks: {baseline}")
    if (
        baseline["stover_50_images"]["file_count"] != 50
        or baseline["stover_50_masks"]["file_count"] != 50
    ):
        raise RuntimeError(f"Expected 50 Stover images and masks: {baseline}")

    review = json.loads(review_path.read_text(encoding="utf-8"))
    approved = {
        image_id
        for image_id, item in review["items"].items()
        if item.get("status") == "approved"
    }
    manifest = [
        json.loads(line)
        for line in integration_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    manifest_ids = {row["image_id"] for row in manifest}
    image_ids = {
        path.stem for path in (staging / "JPEGImages").glob("*.jpg")
    }
    if not (
        len(approved) == len(manifest_ids) == len(image_ids) == 50
        and approved == manifest_ids == image_ids
    ):
        raise RuntimeError(
            "The approved set, integration manifest and image files must match."
        )
    manifest_by_id = {row["image_id"]: row for row in manifest}
    for image_id in sorted(image_ids):
        row = manifest_by_id[image_id]
        if row.get("source_classes_present") != [0]:
            raise RuntimeError(f"Image {image_id} is not soil-only in the manifest.")
        with Image.open(staging / "SegmentationClass" / f"{image_id}.png") as mask:
            if np.any(np.asarray(mask.convert("RGB"))):
                raise RuntimeError(f"Image {image_id} has a non-background target mask.")

    report.mkdir(parents=True, exist_ok=True)
    prediction_directory = report / "predictions"
    overlay_directory = report / "overlays"
    prediction_directory.mkdir(exist_ok=True)
    overlay_directory.mkdir(exist_ok=True)
    model, device, model_size = production._get_model()
    records: list[dict[str, object]] = []

    for index, image_id in enumerate(sorted(image_ids), 1):
        source_path = staging / "JPEGImages" / f"{image_id}.jpg"
        image_bytes = source_path.read_bytes()
        image = _decode_image(image_bytes)
        result = production.segment_automatically(image_bytes)
        mask_bytes = base64.b64decode(result.segmentation_mask_png_base64)
        with Image.open(BytesIO(mask_bytes)) as mask_image:
            mask_rgb = np.asarray(mask_image.convert("RGB"), dtype=np.uint8).copy()
        production_mask = np.all(mask_rgb == (56, 214, 139), axis=2)
        if production_mask.shape != (image.height, image.width):
            raise RuntimeError(f"Production mask size mismatch for {image_id}.")
        false_positive_pixels = int(production_mask.sum())
        if false_positive_pixels != int(result.measured["grain_pixel_count"]):
            raise RuntimeError(f"Production pixel count mismatch for {image_id}.")
        broken_pixels, intact_pixels = _grain_subtypes(
            image, model, device, model_size, production_mask
        )
        if broken_pixels + intact_pixels != false_positive_pixels:
            raise RuntimeError(f"Grain subtype totals mismatch for {image_id}.")

        overlay_bytes = base64.b64decode(
            result.classification_overlay_png_base64
        )
        with Image.open(BytesIO(overlay_bytes)) as overlay_image:
            overlay = Image.alpha_composite(
                image.convert("RGBA"), overlay_image.convert("RGBA")
            ).convert("RGB")
        Image.fromarray(mask_rgb).save(
            prediction_directory / f"{image_id}.png", optimize=True
        )
        overlay.save(
            overlay_directory / f"{image_id}.jpg",
            quality=92,
            optimize=True,
        )
        if result.image_quality is None or result.reliability is None:
            raise RuntimeError(f"Pipeline quality results missing for {image_id}.")
        records.append(
            {
                "image_id": image_id,
                "source_image": source_path.relative_to(PROJECT_ROOT).as_posix(),
                "width": image.width,
                "height": image.height,
                "total_pixels": int(production_mask.size),
                "predicted_intact_pixels": intact_pixels,
                "predicted_broken_pixels": broken_pixels,
                "false_positive_grain_pixels": false_positive_pixels,
                "false_positive_pixel_percent": round(
                    false_positive_pixels / production_mask.size * 100, 6
                ),
                "false_positive_pixel_ratio": (
                    false_positive_pixels / production_mask.size
                ),
                "positive_components": int(result.components_count),
                "shadow_pixel_ratio": result.image_quality.shadow_pixel_ratio,
                "sharpness_score": result.image_quality.sharpness_score,
                "luminance_mean": result.image_quality.luminance_mean,
                "review_required": result.review_required,
                "uncertain_pixel_ratio": (
                    result.reliability.uncertain_pixel_ratio
                ),
            }
        )
        print(
            f"[{index:02d}/50] {image_id}: broken={broken_pixels} "
            f"intact={intact_pixels} total_fp={false_positive_pixels}"
        )

    records.sort(
        key=lambda record: (
            -int(record["false_positive_grain_pixels"]),
            str(record["image_id"]),
        )
    )
    row_count = len(records)
    total_pixels = sum(int(record["total_pixels"]) for record in records)
    total_false_positives = sum(
        int(record["false_positive_grain_pixels"]) for record in records
    )
    positive_records = [
        record
        for record in records
        if int(record["false_positive_grain_pixels"]) > 0
    ]
    fp_values = [
        int(record["false_positive_grain_pixels"]) for record in records
    ]
    positive_fp_values = [
        int(record["false_positive_grain_pixels"]) for record in positive_records
    ]
    positive_shadows = [
        float(record["shadow_pixel_ratio"]) for record in positive_records
    ]
    zero_shadows = [
        float(record["shadow_pixel_ratio"])
        for record in records
        if int(record["false_positive_grain_pixels"]) == 0
    ]
    shadow_ratios = np.asarray(
        [float(record["shadow_pixel_ratio"]) for record in records],
        dtype=np.float64,
    )
    fp_ratios = np.asarray(
        [float(record["false_positive_pixel_ratio"]) for record in records],
        dtype=np.float64,
    )
    shadow_correlation = (
        float(np.corrcoef(shadow_ratios, fp_ratios)[0, 1])
        if np.std(shadow_ratios) > 0 and np.std(fp_ratios) > 0
        else None
    )
    top_shadow_ratios = [
        float(record["shadow_pixel_ratio"]) for record in records[:10]
    ]
    bottom_shadow_ratios = [
        float(record["shadow_pixel_ratio"]) for record in records[-10:]
    ]
    summary: dict[str, object] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation": (
            "Inference-only false-positive evaluation on manually approved "
            "soil-only Stover negatives"
        ),
        "approved_images": row_count,
        "approval_status_count": len(approved),
        "reference_masks": (
            "All-zero background masks for the 50 approved Stover images; "
            "all 50 verified pixel-wise."
        ),
        "checkpoint": checkpoint.relative_to(PROJECT_ROOT).as_posix(),
        "checkpoint_sha256": checkpoint_before,
        "model_name": (
            "SmallSoybeanUNet; full production "
            "automatic_segmentation_service.segment_automatically path"
        ),
        "device": str(device),
        "model_input_size": model_size,
        "production_grain_probability_threshold": (
            production.GRAIN_PROBABILITY_THRESHOLD
        ),
        "production_rule": (
            "sum(softmax(grain class logits)) >= 0.5; unchanged"
        ),
        "subtype_attribution_rule": (
            "Within production-positive pixels only, assign broken/intact by "
            "the higher restored softmax score among the two grain classes; "
            "this partitions the production binary mask."
        ),
        "total_pixels_evaluated": total_pixels,
        "false_positive_grain_pixels_total": total_false_positives,
        "false_positive_broken_pixels_total": sum(
            int(record["predicted_broken_pixels"]) for record in records
        ),
        "false_positive_intact_pixels_total": sum(
            int(record["predicted_intact_pixels"]) for record in records
        ),
        "false_positive_pixel_percent_of_all_pixels": (
            total_false_positives / total_pixels * 100 if total_pixels else 0
        ),
        "images_with_any_false_positive": len(positive_records),
        "images_with_any_false_positive_percent": (
            len(positive_records) / row_count * 100 if row_count else 0
        ),
        "per_image_false_positive_pixels": {
            "mean": statistics.mean(fp_values),
            "median": statistics.median(fp_values),
            "p95_nearest_rank": sorted(fp_values)[
                math.ceil(0.95 * row_count) - 1
            ],
            "max": max(fp_values),
            "min_positive": min(positive_fp_values)
            if positive_fp_values
            else 0,
            "mean_among_positive_images": (
                statistics.mean(positive_fp_values) if positive_fp_values else 0
            ),
        },
        "shadow_diagnostic": {
            "mean_shadow_pixel_ratio_positive_images": (
                statistics.mean(positive_shadows) if positive_shadows else None
            ),
            "mean_shadow_pixel_ratio_zero_fp_images": (
                statistics.mean(zero_shadows) if zero_shadows else None
            ),
            "mean_shadow_pixel_ratio_top_10_fp_images": statistics.mean(
                top_shadow_ratios
            ),
            "mean_shadow_pixel_ratio_bottom_10_fp_images": statistics.mean(
                bottom_shadow_ratios
            ),
            "pearson_correlation_image_shadow_ratio_vs_fp_pixel_ratio": (
                shadow_correlation
            ),
            "note": (
                "Image-level association only; visual inspection is required "
                "to identify the visual cause of each false-positive region."
            ),
        },
        "qualitative_visual_review": {
            "dominant_associations": [
                "Dry, cracked soil crust and polygonal fissure patterns.",
                "Fine, granular or gravelly soil texture, including small stones.",
            ],
            "shadow_assessment": (
                "Shadows are not the dominant explanation: the top ten "
                "false-positive images have a lower mean shadow-pixel ratio "
                "than the bottom ten, and the image-level correlation is weak "
                "and negative. Some strong shadows are mostly excluded while "
                "adjacent soil is marked as grain."
            ),
            "basis": "Manual inspection of the ranked original/prediction/overlay sheets.",
        },
        "highest_false_positive_cases": [
            {
                key: record[key]
                for key in (
                    "image_id",
                    "predicted_broken_pixels",
                    "predicted_intact_pixels",
                    "false_positive_grain_pixels",
                    "false_positive_pixel_percent",
                    "positive_components",
                    "shadow_pixel_ratio",
                )
            }
            for record in records[:10]
        ],
        "integrity_before_inference": {
            "checkpoint_sha256": checkpoint_before,
            **baseline,
        },
        "notes": [
            "No training, threshold adjustment, checkpoint write, original "
            "image write, or reference mask write was performed.",
            "All reported false-positive pixels are production-positive "
            "pixels because each reference mask is soil/background only.",
            "Subtype counts partition the production binary positives using "
            "relative broken/intact class probabilities; the deployed "
            "pipeline emits a grouped grain mask.",
        ],
    }
    with (report / "per_image_metrics.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    _write_comparison_sheets(records, staging, report)

    after = {
        name: _fingerprint(directory)
        for name, directory in source_directories.items()
    }
    checkpoint_after = _sha256_file(checkpoint).hex()
    if checkpoint_after != checkpoint_before:
        raise RuntimeError("The production checkpoint changed during evaluation.")
    if after != baseline:
        raise RuntimeError("An input image or mask changed during evaluation.")
    summary["integrity_checks"] = {
        "checkpoint_unchanged": True,
        "original_800_images_unchanged": (
            after["original_800_images"] == baseline["original_800_images"]
        ),
        "original_800_masks_unchanged": (
            after["original_800_masks"] == baseline["original_800_masks"]
        ),
        "approved_stover_50_images_unchanged": (
            after["stover_50_images"] == baseline["stover_50_images"]
        ),
        "approved_stover_50_masks_unchanged": (
            after["stover_50_masks"] == baseline["stover_50_masks"]
        ),
        "sha256_after": {"checkpoint": checkpoint_after, **after},
    }
    (report / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run unchanged production inference on the approved Stover "
            "soil-negative set."
        )
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "reports" / "stover_negative_eval_20261209",
    )
    arguments = parser.parse_args()
    summary = run_evaluation(arguments.output.resolve())
    print(f"Report: {arguments.output.resolve()}")
    print(
        json.dumps(
            {
                key: summary[key]
                for key in (
                    "false_positive_grain_pixels_total",
                    "false_positive_broken_pixels_total",
                    "false_positive_intact_pixels_total",
                    "images_with_any_false_positive",
                    "images_with_any_false_positive_percent",
                    "per_image_false_positive_pixels",
                    "shadow_diagnostic",
                    "integrity_checks",
                )
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
