from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Sequence

import cv2
import numpy as np
from PIL import Image, ImageFilter

from app.schemas.analysis import PixelSample
from app.experiments.field_validation.manual_knn_service import (
    MAX_SAMPLES_PER_CLASS,
    MIN_SAMPLES_PER_CLASS,
    SAMPLE_PATCH_RADIUS,
    _classify_pixels,
    _feature_image,
    _training_data,
)

PROBABILITY_THRESHOLD = 0.6
FEATURE_HALO = 2


def _feature_region(
    image: Image.Image, box: tuple[int, int, int, int]
) -> np.ndarray:
    x0, y0, x1, y1 = box
    source_x0, source_y0 = max(0, x0 - FEATURE_HALO), max(0, y0 - FEATURE_HALO)
    source_x1 = min(image.width, x1 + FEATURE_HALO)
    source_y1 = min(image.height, y1 + FEATURE_HALO)
    region = image.crop((source_x0, source_y0, source_x1, source_y1))
    pixels = np.asarray(region, dtype=np.float32) / 255
    local_colors = np.asarray(
        region.filter(ImageFilter.BoxBlur(2)), dtype=np.float32
    ) / 255
    edges = np.asarray(
        region.convert("L").filter(ImageFilter.FIND_EDGES), dtype=np.float32
    )[..., None] / 255
    features = np.concatenate((pixels, local_colors, edges), axis=2)
    offset_x, offset_y = x0 - source_x0, y0 - source_y0
    return features[offset_y : offset_y + y1 - y0, offset_x : offset_x + x1 - x0]


def _training_data_at_original_resolution(
    image: Image.Image, samples: Sequence[PixelSample]
) -> tuple[np.ndarray, np.ndarray]:
    points_by_label: dict[str, list[PixelSample]] = {"grao": [], "fundo": []}
    for sample in samples:
        points_by_label[sample.label].append(sample)
    for label, points in points_by_label.items():
        if len(points) < MIN_SAMPLES_PER_CLASS:
            class_name = "grãos" if label == "grao" else "fundo"
            raise ValueError(f"Marque pelo menos {MIN_SAMPLES_PER_CLASS} pontos de {class_name}.")

    training_features: list[np.ndarray] = []
    training_labels: list[np.ndarray] = []
    for label, class_id in (("fundo", 0), ("grao", 1)):
        examples: list[np.ndarray] = []
        for sample in points_by_label[label][:MAX_SAMPLES_PER_CLASS]:
            x = min(image.width - 1, round(sample.x * (image.width - 1)))
            y = min(image.height - 1, round(sample.y * (image.height - 1)))
            x0, x1 = max(0, x - SAMPLE_PATCH_RADIUS), min(
                image.width, x + SAMPLE_PATCH_RADIUS + 1
            )
            y0, y1 = max(0, y - SAMPLE_PATCH_RADIUS), min(
                image.height, y + SAMPLE_PATCH_RADIUS + 1
            )
            examples.extend(_feature_region(image, (x0, y0, x1, y1)).reshape(-1, 7))
        training_features.append(np.stack(examples))
        training_labels.append(
            np.full(len(examples), class_id, dtype=np.uint8)
        )
    return np.concatenate(training_features), np.concatenate(training_labels)


def segment_original_resolution(
    image: Image.Image,
    samples: Sequence[PixelSample],
    tile_size: int = 512,
) -> tuple[np.ndarray, float, int]:
    if tile_size < 8:
        raise ValueError("tile_size deve ser pelo menos 8.")
    image = image.convert("RGB")
    started = perf_counter()
    train_features, train_labels = _training_data_at_original_resolution(
        image, samples
    )
    mask = np.zeros((image.height, image.width), dtype=np.uint8)
    max_feature_tile_bytes = 0
    for y0 in range(0, image.height, tile_size):
        y1 = min(image.height, y0 + tile_size)
        for x0 in range(0, image.width, tile_size):
            x1 = min(image.width, x0 + tile_size)
            features = _feature_region(image, (x0, y0, x1, y1))
            max_feature_tile_bytes = max(max_feature_tile_bytes, features.nbytes)
            probabilities = _classify_pixels(features, train_features, train_labels)
            mask[y0:y1, x0:x1] = probabilities >= PROBABILITY_THRESHOLD
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8))
    return mask, perf_counter() - started, max_feature_tile_bytes


def segment_reduced_resolution(
    image: Image.Image, samples: Sequence[PixelSample]
) -> tuple[np.ndarray, float]:
    started = perf_counter()
    _, features = _feature_image(image.convert("RGB"))
    train_features, train_labels = _training_data(features, samples)
    probabilities = _classify_pixels(features, train_features, train_labels)
    mask = (probabilities >= PROBABILITY_THRESHOLD).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8))
    return mask, perf_counter() - started


def load_experiment_image(path: Path) -> Image.Image:
    with Image.open(path) as source:
        if source.width * source.height > 20_000_000:
            raise ValueError("A imagem excede o limite experimental de 20 megapixels.")
        source.load()
        return source.convert("RGB")
