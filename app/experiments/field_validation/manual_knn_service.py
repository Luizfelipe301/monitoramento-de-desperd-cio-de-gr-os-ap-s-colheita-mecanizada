"""Per-image supervised k-NN retained only for offline comparison experiments."""

from collections.abc import Sequence
from base64 import b64encode
from http import HTTPStatus
from io import BytesIO

import cv2
import numpy as np
from fastapi import HTTPException
from PIL import Image, ImageFilter, UnidentifiedImageError

from app.schemas.analysis import (
    ConnectedComponentRead,
    DetectionRead,
    ImageDetectionRead,
    PixelSample,
)
from app.services.component_analysis import (
    DEFAULT_MIN_COMPONENT_AREA_PIXELS,
    analyze_binary_mask,
    draw_component_annotations,
)
from app.services.detection_service import (
    ALLOWED_IMAGE_FORMATS,
    MAX_IMAGE_PIXELS,
    MAX_IMAGE_UPLOAD_BYTES,
)

MAX_CLASSIFIER_IMAGE_SIDE = 400
MIN_SAMPLES_PER_CLASS = 3
MAX_SAMPLES_PER_CLASS = 100
SAMPLE_PATCH_RADIUS = 2
NEIGHBORS = 5
MIN_COMPONENT_AREA_RATIO = 0.00005


def _decode_image(image_data: bytes) -> Image.Image:
    if not image_data:
        raise HTTPException(
            status_code=HTTPStatus.UNPROCESSABLE_ENTITY,
            detail="O arquivo enviado está vazio.",
        )
    if len(image_data) > MAX_IMAGE_UPLOAD_BYTES:
        raise HTTPException(
            status_code=HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
            detail="A imagem excede o limite de 10 MiB.",
        )
    try:
        with Image.open(BytesIO(image_data)) as image:
            if image.format not in ALLOWED_IMAGE_FORMATS:
                raise HTTPException(
                    status_code=HTTPStatus.UNPROCESSABLE_ENTITY,
                    detail="Envie uma imagem JPEG, PNG ou WEBP.",
                )
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise HTTPException(
                    status_code=HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                    detail="A imagem excede o limite de 20 megapixels.",
                )
            image.load()
            return image.convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise HTTPException(
            status_code=HTTPStatus.UNPROCESSABLE_ENTITY,
            detail="O arquivo enviado não contém uma imagem válida.",
        ) from error


def _feature_image(image: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    width, height = image.size
    scale = min(1.0, MAX_CLASSIFIER_IMAGE_SIDE / max(width, height))
    if scale < 1:
        image = image.resize(
            (max(1, round(width * scale)), max(1, round(height * scale))),
            Image.Resampling.BILINEAR,
        )

    pixels = np.asarray(image, dtype=np.float32) / 255
    local_colors = np.asarray(
        image.filter(ImageFilter.BoxBlur(2)), dtype=np.float32
    ) / 255
    edges = np.asarray(
        image.convert("L").filter(ImageFilter.FIND_EDGES), dtype=np.float32
    )[..., None] / 255
    features = np.concatenate((pixels, local_colors, edges), axis=2)
    return image, features


def _training_data(
    features: np.ndarray, samples: Sequence[PixelSample]
) -> tuple[np.ndarray, np.ndarray]:
    height, width = features.shape[:2]
    points_by_label: dict[str, list[PixelSample]] = {"grao": [], "fundo": []}
    for sample in samples:
        points_by_label[sample.label].append(sample)

    for label, points in points_by_label.items():
        if len(points) < MIN_SAMPLES_PER_CLASS:
            raise HTTPException(
                status_code=HTTPStatus.UNPROCESSABLE_ENTITY,
                detail=(
                    f"Marque pelo menos {MIN_SAMPLES_PER_CLASS} pontos de "
                    f"{'grãos' if label == 'grao' else 'fundo'}."
                ),
            )

    train_features: list[np.ndarray] = []
    train_labels: list[np.ndarray] = []
    for label, class_id in (("fundo", 0), ("grao", 1)):
        points = points_by_label[label][:MAX_SAMPLES_PER_CLASS]
        coordinates = [
            (
                min(width - 1, round(sample.x * (width - 1))),
                min(height - 1, round(sample.y * (height - 1))),
            )
            for sample in points
        ]
        examples = []
        for x, y in coordinates:
            for sample_y in range(
                max(0, y - SAMPLE_PATCH_RADIUS),
                min(height, y + SAMPLE_PATCH_RADIUS + 1),
            ):
                for sample_x in range(
                    max(0, x - SAMPLE_PATCH_RADIUS),
                    min(width, x + SAMPLE_PATCH_RADIUS + 1),
                ):
                    examples.append(features[sample_y, sample_x])
        train_features.append(np.stack(examples))
        train_labels.append(np.full(len(examples), class_id, dtype=np.uint8))

    return np.concatenate(train_features), np.concatenate(train_labels)


def _classify_pixels(
    features: np.ndarray, train_features: np.ndarray, train_labels: np.ndarray
) -> np.ndarray:
    pixels = features.reshape(-1, features.shape[2])
    grain_probabilities = np.empty(len(pixels), dtype=np.float32)
    neighbor_count = min(NEIGHBORS, len(train_labels))
    train_squared = np.sum(train_features * train_features, axis=1)

    for start in range(0, len(pixels), 1024):
        batch = pixels[start : start + 1024]
        distances = (
            np.sum(batch * batch, axis=1, keepdims=True)
            + train_squared[None, :]
            - 2 * batch @ train_features.T
        )
        neighbors = np.argpartition(
            distances, neighbor_count - 1, axis=1
        )[:, :neighbor_count]
        grain_probabilities[start : start + len(batch)] = np.mean(
            train_labels[neighbors], axis=1
        )
    return grain_probabilities.reshape(features.shape[:2])


def learn_image(
    image_data: bytes, samples: Sequence[PixelSample]
) -> ImageDetectionRead:
    image = _decode_image(image_data)
    classifier_image, features = _feature_image(image)
    train_features, train_labels = _training_data(features, samples)
    grain_probabilities = _classify_pixels(features, train_features, train_labels)
    mask = (grain_probabilities >= 0.6).astype(np.uint8)
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8)
    )
    overlay_pixels = np.empty((*mask.shape, 4), dtype=np.uint8)
    overlay_pixels[mask == 1] = (56, 214, 139, 112)
    overlay_pixels[mask == 0] = (255, 99, 99, 72)
    overlay_buffer = BytesIO()
    Image.fromarray(overlay_pixels).save(overlay_buffer, format="PNG")
    mask_pixels = np.zeros((*mask.shape, 3), dtype=np.uint8)
    mask_pixels[mask == 1] = (56, 214, 139)
    mask_buffer = BytesIO()
    Image.fromarray(mask_pixels).save(mask_buffer, format="PNG")
    minimum_component_area = max(
        DEFAULT_MIN_COMPONENT_AREA_PIXELS, int(mask.size * MIN_COMPONENT_AREA_RATIO)
    )
    component_analysis = analyze_binary_mask(
        mask, min_area_pixels=minimum_component_area, connectivity=8
    )
    component_visualization = draw_component_annotations(
        np.asarray(classifier_image, dtype=np.uint8), component_analysis
    )
    component_visualization_buffer = BytesIO()
    Image.fromarray(component_visualization).save(
        component_visualization_buffer, format="PNG"
    )

    resized_width, resized_height = classifier_image.size
    original_width, original_height = image.size
    scale_x = original_width / resized_width
    scale_y = original_height / resized_height
    detections = []

    for component in component_analysis.components:
        x = component.x
        y = component.y
        width = component.width_pixels
        height = component.height_pixels
        component_mask = (
            component_analysis.labels[y : y + height, x : x + width]
            == component.label
        )
        confidence = float(
            np.mean(grain_probabilities[y : y + height, x : x + width][component_mask])
        )
        detections.append(
            DetectionRead(
                class_id=0,
                class_name="regiao_grao",
                confidence=min(1.0, confidence),
                bbox_xyxy=(
                    x * scale_x,
                    y * scale_y,
                    min(original_width, (x + width) * scale_x),
                    min(original_height, (y + height) * scale_y),
                ),
            )
        )

    return ImageDetectionRead(
        model_name="k-NN supervisionado por amostras da imagem",
        detections_count=len(detections),
        detections=detections,
        classification_overlay_png_base64=b64encode(
            overlay_buffer.getvalue()
        ).decode("ascii"),
        segmentation_mask_png_base64=b64encode(mask_buffer.getvalue()).decode("ascii"),
        component_visualization_png_base64=b64encode(
            component_visualization_buffer.getvalue()
        ).decode("ascii"),
        components_count=len(component_analysis.components),
        components=[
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
        ],
        source_image_width=original_width,
        source_image_height=original_height,
        mask_width=component_analysis.width,
        mask_height=component_analysis.height,
    )
