from __future__ import annotations

from base64 import b64encode
from http import HTTPStatus
from io import BytesIO
from pathlib import Path
import pickle
from threading import Lock

import cv2
import numpy as np
import torch
from fastapi import HTTPException
from PIL import Image

from app.core.config import PROJECT_ROOT, SOYBEAN_SEGMENTATION_MODEL_PATH
from app.ml.segmentation_model import SmallSoybeanUNet
from app.ml.segmentation_inference import (
    load_segmentation_model,
    predict_grain_probability,
)
from app.schemas.analysis import (
    ConnectedComponentRead,
    ImageDetectionRead,
)
from app.services.component_analysis import (
    ConnectedComponentsResult,
    DEFAULT_MIN_COMPONENT_AREA_PIXELS,
    analyze_binary_mask,
)
from app.services.detection_service import _decode_image
from app.services.image_analysis_service import (
    analyze_image_quality,
    analyze_reliability,
    analyze_spatial_distribution,
)

GRAIN_PROBABILITY_THRESHOLD = 0.5
HIGH_FOREGROUND_COVERAGE_REVIEW_THRESHOLD = 0.95
MAX_DISPLAY_IMAGE_SIDE = 1280
_MODEL_LOCK = Lock()
_MODEL: SmallSoybeanUNet | None = None
_MODEL_PATH: Path | None = None
_MODEL_DEVICE: torch.device | None = None
_MODEL_INPUT_SIZE: int | None = None


def _resolve_model_path() -> Path:
    if not SOYBEAN_SEGMENTATION_MODEL_PATH:
        raise HTTPException(
            status_code=HTTPStatus.SERVICE_UNAVAILABLE,
            detail="Configure SOYBEAN_SEGMENTATION_MODEL_PATH com os pesos U-Net.",
        )
    path = Path(SOYBEAN_SEGMENTATION_MODEL_PATH)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def _load_model(path: Path) -> tuple[SmallSoybeanUNet, torch.device, int]:
    try:
        return load_segmentation_model(path)
    except FileNotFoundError as error:
        raise HTTPException(
            status_code=HTTPStatus.SERVICE_UNAVAILABLE,
            detail=f"Pesos de segmentação automática não encontrados: {path}",
        ) from error
    except (
        OSError,
        EOFError,
        pickle.UnpicklingError,
        RuntimeError,
        ValueError,
    ) as error:
        raise HTTPException(
            status_code=HTTPStatus.SERVICE_UNAVAILABLE,
            detail="Não foi possível carregar os pesos de segmentação automática.",
        ) from error


def _get_model() -> tuple[SmallSoybeanUNet, torch.device, int]:
    global _MODEL, _MODEL_PATH, _MODEL_DEVICE, _MODEL_INPUT_SIZE
    path = _resolve_model_path()
    with _MODEL_LOCK:
        if _MODEL is None or _MODEL_PATH != path:
            model, device, image_size = _load_model(path)
            _MODEL = model
            _MODEL_PATH = path
            _MODEL_DEVICE = device
            _MODEL_INPUT_SIZE = image_size
        if _MODEL_DEVICE is None or _MODEL_INPUT_SIZE is None:
            raise RuntimeError("O modelo automático não foi inicializado corretamente.")
        return _MODEL, _MODEL_DEVICE, _MODEL_INPUT_SIZE


def _display_size(width: int, height: int) -> tuple[int, int]:
    scale = min(1.0, MAX_DISPLAY_IMAGE_SIDE / max(width, height))
    return max(1, round(width * scale)), max(1, round(height * scale))


def _png_base64(image: Image.Image) -> str:
    buffer = BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    return b64encode(buffer.getvalue()).decode("ascii")


def _component_visualization(
    image: Image.Image, analysis: ConnectedComponentsResult
) -> Image.Image:
    display_width, display_height = _display_size(*image.size)
    display = np.asarray(
        image.resize(
            (display_width, display_height),
            Image.Resampling.BILINEAR,
        ),
        dtype=np.uint8,
    ).copy()
    scale_x = display_width / image.width
    scale_y = display_height / image.height
    for component in analysis.components:
        component_mask = (
            analysis.labels[
                component.y : component.y + component.height_pixels,
                component.x : component.x + component.width_pixels,
            ]
            == component.label
        ).astype(np.uint8)
        contours, _ = cv2.findContours(
            component_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        for contour in contours:
            contour = contour.astype(np.float32)
            contour[:, 0, 0] = (contour[:, 0, 0] + component.x) * scale_x
            contour[:, 0, 1] = (contour[:, 0, 1] + component.y) * scale_y
            cv2.drawContours(
                display,
                [np.rint(contour).astype(np.int32)],
                -1,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
        origin = (
            round(component.centroid_x * scale_x),
            round(component.centroid_y * scale_y),
        )
        cv2.putText(
            display,
            str(component.id),
            origin,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            display,
            str(component.id),
            origin,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 220, 40),
            1,
            cv2.LINE_AA,
        )
    return Image.fromarray(display)


def segment_automatically(image_data: bytes) -> ImageDetectionRead:
    image = _decode_image(image_data)
    image_quality = analyze_image_quality(image)
    model, device, image_size = _get_model()
    try:
        grain_probability = predict_grain_probability(
            image, model, device, image_size
        )
    except RuntimeError as error:
        raise HTTPException(
            status_code=HTTPStatus.SERVICE_UNAVAILABLE,
            detail="O modelo não conseguiu processar esta imagem.",
        ) from error

    mask = (grain_probability >= GRAIN_PROBABILITY_THRESHOLD).astype(np.uint8)
    predicted_grain_area_ratio = float(mask.mean())
    review_reasons = list(image_quality.checks)
    spatial_distribution = analyze_spatial_distribution(mask)
    if predicted_grain_area_ratio >= HIGH_FOREGROUND_COVERAGE_REVIEW_THRESHOLD:
        review_reasons.append(
            "A máscara cobre pelo menos 95% da imagem, acima da cobertura "
            "observada nas imagens de referência; revise o resultado."
        )
    reliability = analyze_reliability(
        grain_probability,
        mask,
        predicted_grain_area_ratio >= HIGH_FOREGROUND_COVERAGE_REVIEW_THRESHOLD,
        tuple(image_quality.checks),
    )
    review_reasons.extend(reliability.reasons)
    review_reasons = list(dict.fromkeys(review_reasons))
    component_analysis = analyze_binary_mask(
        mask, min_area_pixels=DEFAULT_MIN_COMPONENT_AREA_PIXELS, connectivity=8
    )

    display_size = _display_size(*image.size)
    display_mask = cv2.resize(
        mask,
        display_size,
        interpolation=cv2.INTER_NEAREST,
    )
    overlay_pixels = np.zeros((*display_mask.shape, 4), dtype=np.uint8)
    overlay_pixels[display_mask == 1] = (56, 214, 139, 128)
    mask_pixels = np.zeros((*mask.shape, 3), dtype=np.uint8)
    mask_pixels[mask == 1] = (56, 214, 139)

    original_width, original_height = image.size
    components = [
        ConnectedComponentRead(
            id=component.id,
            area_pixels=component.area_pixels,
            x=component.x,
            y=component.y,
            width_pixels=component.width_pixels,
            height_pixels=component.height_pixels,
            centroid_x=component.centroid_x,
            centroid_y=component.centroid_y,
        )
        for component in component_analysis.components
    ]
    return ImageDetectionRead(
        model_name="U-Net semântico MOQPA (4 classes agrupadas em grão/fundo)",
        detections_count=0,
        detections=[],
        classification_overlay_png_base64=_png_base64(Image.fromarray(overlay_pixels)),
        segmentation_mask_png_base64=_png_base64(Image.fromarray(mask_pixels)),
        component_visualization_png_base64=_png_base64(
            _component_visualization(image, component_analysis)
        ),
        components_count=len(components),
        components=components,
        source_image_width=original_width,
        source_image_height=original_height,
        mask_width=component_analysis.width,
        mask_height=component_analysis.height,
        predicted_grain_area_ratio=predicted_grain_area_ratio,
        review_required=bool(review_reasons),
        review_reasons=review_reasons,
        image_quality={
            "sufficient_resolution": image_quality.sufficient_resolution,
            "sharpness_score": image_quality.sharpness_score,
            "luminance_mean": image_quality.luminance_mean,
            "shadow_pixel_ratio": image_quality.shadow_pixel_ratio,
            "checks": list(image_quality.checks),
        },
        spatial_distribution={
            "grid_rows": spatial_distribution.grid_rows,
            "grid_columns": spatial_distribution.grid_columns,
            "region_grain_ratios": list(spatial_distribution.region_grain_ratios),
            "coefficient_of_variation": spatial_distribution.coefficient_of_variation,
            "uniformity_status": spatial_distribution.uniformity_status,
        },
        reliability={
            "threshold_mean_distance": reliability.threshold_mean_distance,
            "uncertain_pixel_ratio": reliability.uncertain_pixel_ratio,
            "inconclusive": reliability.inconclusive,
            "reasons": list(reliability.reasons),
        },
        measured={
            "source_image_width": original_width,
            "source_image_height": original_height,
            "grain_pixel_count": int(mask.sum()),
            "total_pixel_count": int(mask.size),
            "predicted_grain_area_ratio": predicted_grain_area_ratio,
        },
        calculated={
            "components_count": len(components),
            "spatial_grid": "3x3",
            "uniformity_status": spatial_distribution.uniformity_status,
        },
        estimated={
            "grains_count": None,
            "grains_per_square_meter": None,
            "loss_kg_per_hectare": None,
            "loss_sacks_per_hectare": None,
        },
        unavailable={
            "grain_count": "Contagem individual não validada; componentes conectados não equivalem a grãos.",
            "agronomic_calibration": "Calibração da área, massa média e rendimento não foram fornecidos.",
        },
    )
