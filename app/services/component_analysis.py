from dataclasses import dataclass

import cv2
import numpy as np

DEFAULT_MIN_COMPONENT_AREA_PIXELS = 4


@dataclass(frozen=True)
class ConnectedComponent:
    id: int
    label: int
    area_pixels: int
    x: int
    y: int
    width_pixels: int
    height_pixels: int
    centroid_x: float
    centroid_y: float


@dataclass(frozen=True)
class ConnectedComponentsResult:
    width: int
    height: int
    labels: np.ndarray
    components: tuple[ConnectedComponent, ...]


def analyze_binary_mask(
    mask: np.ndarray,
    min_area_pixels: int = DEFAULT_MIN_COMPONENT_AREA_PIXELS,
    connectivity: int = 8,
) -> ConnectedComponentsResult:
    """Find foreground components; touching grains stay merged into one component."""
    values = np.asarray(mask)
    if values.ndim != 2 or values.size == 0:
        raise ValueError("A máscara precisa ser um array 2D não vazio.")
    if not (
        np.issubdtype(values.dtype, np.number)
        or np.issubdtype(values.dtype, np.bool_)
    ) or np.issubdtype(values.dtype, np.complexfloating):
        raise TypeError("A máscara precisa conter valores numéricos ou booleanos.")
    if not np.isfinite(values).all():
        raise ValueError("A máscara não pode conter valores não finitos.")
    if min_area_pixels < 1:
        raise ValueError("min_area_pixels precisa ser pelo menos 1.")
    if connectivity not in (4, 8):
        raise ValueError("connectivity precisa ser 4 ou 8.")

    binary_mask = (values != 0).astype(np.uint8)
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary_mask, connectivity=connectivity
    )
    components = []
    for label in range(1, count):
        x, y, width, height, area = (int(value) for value in stats[label])
        if area < min_area_pixels:
            continue
        components.append(
            ConnectedComponent(
                id=len(components) + 1,
                label=label,
                area_pixels=area,
                x=x,
                y=y,
                width_pixels=width,
                height_pixels=height,
                centroid_x=float(centroids[label][0]),
                centroid_y=float(centroids[label][1]),
            )
        )

    return ConnectedComponentsResult(
        width=int(binary_mask.shape[1]),
        height=int(binary_mask.shape[0]),
        labels=labels,
        components=tuple(components),
    )


def draw_component_annotations(
    image_rgb: np.ndarray, analysis: ConnectedComponentsResult
) -> np.ndarray:
    image = np.asarray(image_rgb)
    if image.ndim != 3 or image.shape != (analysis.height, analysis.width, 3):
        raise ValueError("A imagem RGB precisa ter as mesmas dimensões da máscara.")

    annotated = image.astype(np.uint8, copy=True)
    for component in analysis.components:
        x2 = component.x + component.width_pixels
        y2 = component.y + component.height_pixels
        component_mask = (
            analysis.labels[component.y:y2, component.x:x2] == component.label
        ).astype(np.uint8)
        contours, _ = cv2.findContours(
            component_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
            offset=(component.x, component.y),
        )
        cv2.drawContours(annotated, contours, -1, (255, 255, 255), 1, cv2.LINE_AA)
        text_origin = (round(component.centroid_x), round(component.centroid_y))
        cv2.putText(
            annotated,
            str(component.id),
            text_origin,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            annotated,
            str(component.id),
            text_origin,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return annotated
