from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from time import perf_counter

import cv2
import numpy as np


def binary_metrics(
    prediction: np.ndarray, reference: np.ndarray
) -> dict[str, float | int | None]:
    if prediction.shape != reference.shape:
        raise ValueError("Predição e referência devem ter a mesma resolução.")
    predicted = prediction > 0
    truth = reference > 0
    true_positive = int(np.count_nonzero(predicted & truth))
    false_positive = int(np.count_nonzero(predicted & ~truth))
    false_negative = int(np.count_nonzero(~predicted & truth))
    union = true_positive + false_positive + false_negative
    return {
        "iou": true_positive / union if union else None,
        "precision": (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive
            else None
        ),
        "recall": (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative
            else None
        ),
        "true_positive_pixels": true_positive,
        "false_positive_pixels": false_positive,
        "false_negative_pixels": false_negative,
    }


def _renumber_labels(labels: np.ndarray, min_area: int) -> np.ndarray:
    if min_area < 1:
        raise ValueError("min_area deve ser maior que zero.")
    areas = np.bincount(labels.ravel())
    keep = areas >= min_area
    keep[0] = False
    kept_ids = np.flatnonzero(keep)
    if len(kept_ids) > np.iinfo(np.uint16).max:
        raise ValueError("Há mais de 65.535 objetos; PNG 16-bit não é suficiente.")
    remap = np.zeros(len(areas), dtype=np.int32)
    remap[kept_ids] = np.arange(1, len(kept_ids) + 1, dtype=np.int32)
    return remap[labels]


def connected_component_labels(mask: np.ndarray, min_area: int = 6) -> np.ndarray:
    binary = (mask > 0).astype(np.uint8)
    _, labels = cv2.connectedComponents(binary, connectivity=8)
    return _renumber_labels(labels, min_area)


def _distance_seeds(
    mask: np.ndarray, min_distance: int, min_peak_height: float
) -> tuple[np.ndarray, np.ndarray]:
    if min_distance < 1 or min_peak_height < 0:
        raise ValueError("Parâmetros de Distance Transform inválidos.")
    binary = (mask > 0).astype(np.uint8)
    distance = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    component_count, components, stats, _ = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )
    seeds: list[tuple[int, int, int]] = []
    for component_id in range(1, component_count):
        x, y, width, height, _ = stats[component_id]
        component_region = components[y : y + height, x : x + width]
        distance_region = distance[y : y + height, x : x + width]
        padded_x0, padded_y0 = max(0, x - 1), max(0, y - 1)
        padded_x1 = min(binary.shape[1], x + width + 1)
        padded_y1 = min(binary.shape[0], y + height + 1)
        padded_component = components[padded_y0:padded_y1, padded_x0:padded_x1]
        padded_distance = distance[padded_y0:padded_y1, padded_x0:padded_x1]
        component_distance = np.where(
            padded_component == component_id, padded_distance, 0
        )
        dilation = cv2.dilate(
            component_distance, np.ones((3, 3), dtype=np.uint8)
        )
        offset_x, offset_y = x - padded_x0, y - padded_y0
        dilation_region = dilation[
            offset_y : offset_y + height, offset_x : offset_x + width
        ]
        peak_candidates = (
            (component_region == component_id)
            & (distance_region >= dilation_region - 1e-6)
            & (distance_region >= min_peak_height)
        ).astype(np.uint8)
        peak_count, peak_labels = cv2.connectedComponents(
            peak_candidates, connectivity=8
        )
        component_peaks: list[tuple[int, int, float]] = []
        for peak_id in range(1, peak_count):
            py, px = np.where(peak_labels == peak_id)
            selected = int(np.argmax(distance_region[py, px]))
            component_peaks.append(
                (
                    int(px[selected] + x),
                    int(py[selected] + y),
                    float(distance_region[py[selected], px[selected]]),
                )
            )
        component_peaks.sort(key=lambda point: point[2], reverse=True)
        selected_peaks: list[tuple[int, int, float]] = []
        for point in component_peaks:
            if all(
                (point[0] - chosen[0]) ** 2 + (point[1] - chosen[1]) ** 2
                >= min_distance**2
                for chosen in selected_peaks
            ):
                selected_peaks.append(point)
        if not selected_peaks:
            component_y, component_x = np.where(component_region == component_id)
            selected = int(np.argmax(distance_region[component_y, component_x]))
            selected_peaks.append(
                (
                    int(component_x[selected] + x),
                    int(component_y[selected] + y),
                    float(distance_region[component_y[selected], component_x[selected]]),
                )
            )
        seeds.extend(
            (component_id, x, y) for x, y, _ in selected_peaks
        )
    return distance, np.asarray(seeds, dtype=np.int32).reshape(-1, 3)


def distance_transform_labels(
    mask: np.ndarray,
    min_area: int = 6,
    min_distance: int = 12,
    min_peak_height: float = 3.0,
) -> np.ndarray:
    _, seeds = _distance_seeds(mask, min_distance, min_peak_height)
    components_count, components, stats, _ = cv2.connectedComponentsWithStats(
        (mask > 0).astype(np.uint8), connectivity=8
    )
    seeds_by_component: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for component_id, x, y in seeds:
        seeds_by_component[int(component_id)].append((int(x), int(y)))
    labels = np.zeros(mask.shape, dtype=np.int32)
    next_id = 1
    for component_id in range(1, components_count):
        x, y, width, height, _ = stats[component_id]
        component_region = components[y : y + height, x : x + width]
        component_y, component_x = np.where(component_region == component_id)
        component_seeds = np.asarray(
            seeds_by_component.get(component_id, []), dtype=np.float32
        ).reshape(-1, 2)
        if not len(component_seeds):
            continue
        centers = component_seeds - (x, y)
        for start in range(0, len(component_x), 8192):
            end = min(len(component_x), start + 8192)
            dx = component_x[start:end, None] - centers[None, :, 0]
            dy = component_y[start:end, None] - centers[None, :, 1]
            nearest = np.argmin(dx * dx + dy * dy, axis=1)
            labels[
                component_y[start:end] + y, component_x[start:end] + x
            ] = (
                nearest + next_id
            )
        next_id += len(centers)
    return _renumber_labels(labels, min_area)


def watershed_labels(
    mask: np.ndarray,
    image_rgb: np.ndarray,
    min_area: int = 6,
    min_distance: int = 12,
    min_peak_height: float = 3.0,
) -> np.ndarray:
    if image_rgb.shape[:2] != mask.shape or image_rgb.ndim != 3:
        raise ValueError("A imagem RGB e a máscara devem ter a mesma resolução.")
    _, seeds = _distance_seeds(mask, min_distance, min_peak_height)
    markers = np.zeros(mask.shape, dtype=np.int32)
    markers[mask == 0] = 1
    for label, (_, x, y) in enumerate(seeds, start=2):
        markers[y, x] = label
    if not len(seeds):
        return np.zeros(mask.shape, dtype=np.int32)
    cv2.watershed(np.ascontiguousarray(image_rgb, dtype=np.uint8), markers)
    labels = np.where((mask > 0) & (markers >= 2), markers - 1, 0)
    return _renumber_labels(labels, min_area)


def instance_metrics(
    prediction: np.ndarray,
    reference: np.ndarray,
    iou_threshold: float = 0.5,
    overlap_threshold: float = 0.1,
) -> dict[str, float | int]:
    if prediction.shape != reference.shape:
        raise ValueError("Predição e referência devem ter a mesma resolução.")
    if not 0 < iou_threshold <= 1 or not 0 < overlap_threshold <= 1:
        raise ValueError("Os limiares de IoU e sobreposição devem estar em (0, 1].")
    if not np.issubdtype(prediction.dtype, np.integer) or not np.issubdtype(
        reference.dtype, np.integer
    ):
        raise ValueError("Os mapas de instâncias devem usar rótulos inteiros.")
    if np.any(prediction < 0) or np.any(reference < 0):
        raise ValueError("Os mapas de instâncias não podem conter IDs negativos.")
    predicted_areas_array = np.bincount(prediction.ravel())
    truth_areas_array = np.bincount(reference.ravel())
    predicted_ids = [
        int(value) for value in np.flatnonzero(predicted_areas_array[1:]) + 1
    ]
    truth_ids = [int(value) for value in np.flatnonzero(truth_areas_array[1:]) + 1]
    predicted_areas = {
        label: int(predicted_areas_array[label]) for label in predicted_ids
    }
    truth_areas = {label: int(truth_areas_array[label]) for label in truth_ids}
    overlaps: dict[tuple[int, int], int] = defaultdict(int)
    base = max(predicted_ids, default=0) + 1
    for row in range(0, prediction.shape[0], 256):
        pred_tile = prediction[row : row + 256]
        truth_tile = reference[row : row + 256]
        valid = (pred_tile > 0) & (truth_tile > 0)
        if not np.any(valid):
            continue
        encoded = (
            truth_tile[valid].astype(np.int64) * base
            + pred_tile[valid].astype(np.int64)
        )
        values, counts = np.unique(encoded, return_counts=True)
        for value, count in zip(values, counts):
            overlaps[(int(value // base), int(value % base))] += int(count)

    ious: dict[tuple[int, int], float] = {}
    truth_coverage: dict[tuple[int, int], float] = {}
    for (truth_id, pred_id), intersection in overlaps.items():
        union = truth_areas[truth_id] + predicted_areas[pred_id] - intersection
        ious[(truth_id, pred_id)] = intersection / union
        truth_coverage[(truth_id, pred_id)] = intersection / truth_areas[truth_id]

    eligible: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for (truth_id, pred_id), iou in ious.items():
        if iou >= iou_threshold:
            eligible[truth_id].append((pred_id, iou))
    prediction_match: dict[int, int] = {}

    def assign(truth_id: int, visited: set[int]) -> bool:
        for pred_id, _ in sorted(
            eligible[truth_id], key=lambda pair: pair[1], reverse=True
        ):
            if pred_id in visited:
                continue
            visited.add(pred_id)
            if pred_id not in prediction_match or assign(
                prediction_match[pred_id], visited
            ):
                prediction_match[pred_id] = truth_id
                return True
        return False

    for truth_id in truth_ids:
        assign(truth_id, set())
    matched = len(prediction_match)
    false_positives = len(predicted_ids) - matched
    missed = len(truth_ids) - matched
    matched_ious = [
        ious[(truth_id, pred_id)]
        for pred_id, truth_id in prediction_match.items()
    ]
    merged_truths: dict[int, set[int]] = defaultdict(set)
    fragmented_predictions: dict[int, set[int]] = defaultdict(set)
    for (truth_id, pred_id), coverage in truth_coverage.items():
        if coverage >= overlap_threshold:
            merged_truths[pred_id].add(truth_id)
            fragmented_predictions[truth_id].add(pred_id)
    merged = sum(len(merged_truths[pred_id]) > 1 for pred_id in predicted_ids)
    fragmented = sum(
        len(fragmented_predictions[truth_id]) > 1 for truth_id in truth_ids
    )
    return {
        "predicted_objects": len(predicted_ids),
        "reference_objects": len(truth_ids),
        "correctly_matched": matched,
        "false_positives": false_positives,
        "missed_objects": missed,
        "merged_predictions": int(merged),
        "fragmented_references": int(fragmented),
        "precision": matched / len(predicted_ids) if predicted_ids else 0.0,
        "recall": matched / len(truth_ids) if truth_ids else 0.0,
        "mean_matched_iou": (
            float(np.mean(matched_ious)) if matched_ious else 0.0
        ),
        "iou_threshold": iou_threshold,
        "overlap_threshold": overlap_threshold,
    }


def time_algorithm(
    function: Callable[..., np.ndarray], *args: object, **kwargs: object
) -> tuple[np.ndarray, float]:
    started = perf_counter()
    labels = function(*args, **kwargs)
    return labels, perf_counter() - started
