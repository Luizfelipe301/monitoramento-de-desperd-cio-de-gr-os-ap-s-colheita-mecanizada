import base64
from io import BytesIO

import pytest
from fastapi import HTTPException
import numpy as np
from PIL import Image, ImageDraw

from app.schemas.analysis import PixelSample
from app.experiments.field_validation.manual_knn_service import learn_image


def _sample_image() -> bytes:
    image = Image.new("RGB", (64, 64), color=(30, 70, 25))
    draw = ImageDraw.Draw(image)
    for center in ((16, 16), (32, 32), (48, 48)):
        x, y = center
        draw.ellipse((x - 5, y - 4, x + 5, y + 4), fill=(220, 180, 80))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _samples() -> list[PixelSample]:
    return [
        PixelSample(x=x / 63, y=y / 63, label=label)
        for x, y, label in (
            (16, 16, "grao"),
            (32, 32, "grao"),
            (48, 48, "grao"),
            (6, 48, "fundo"),
            (48, 6, "fundo"),
            (6, 6, "fundo"),
        )
    ]


def test_knn_learns_from_grain_and_background_samples() -> None:
    result = learn_image(_sample_image(), _samples())

    assert result.model_name.startswith("k-NN supervisionado")
    assert result.classification_overlay_png_base64
    overlay_bytes = base64.b64decode(result.classification_overlay_png_base64)
    with Image.open(BytesIO(overlay_bytes)) as overlay:
        assert overlay.mode == "RGBA"
        assert overlay.size == (64, 64)
        colors = {tuple(color) for color in np.asarray(overlay).reshape(-1, 4)}
    assert (56, 214, 139, 112) in colors
    assert (255, 99, 99, 72) in colors
    mask_bytes = base64.b64decode(result.segmentation_mask_png_base64)
    with Image.open(BytesIO(mask_bytes)) as mask:
        assert mask.mode == "RGB"
        assert mask.size == (64, 64)
        mask_colors = {tuple(color) for color in np.asarray(mask).reshape(-1, 3)}
    assert (56, 214, 139) in mask_colors
    assert (0, 0, 0) in mask_colors
    assert result.detections_count == 3
    assert all(detection.class_name == "regiao_grao" for detection in result.detections)
    assert all(detection.confidence >= 0.6 for detection in result.detections)
    assert result.detections[0].bbox_xyxy[0] < result.detections[0].bbox_xyxy[2]
    assert result.components_count == 3
    assert len(result.components) == result.components_count
    assert all(component.area_pixels >= 4 for component in result.components)
    assert (result.source_image_width, result.source_image_height) == (64, 64)
    assert (result.mask_width, result.mask_height) == (64, 64)
    component_bytes = base64.b64decode(result.component_visualization_png_base64)
    with Image.open(BytesIO(component_bytes)) as visualization:
        assert visualization.size == (result.mask_width, result.mask_height)


def test_knn_requires_samples_for_both_classes() -> None:
    samples = [PixelSample(x=0.25, y=0.25, label="grao")] * 3

    with pytest.raises(HTTPException, match="pontos de fundo") as error:
        learn_image(_sample_image(), samples)

    assert error.value.status_code == 422


def test_learning_result_reports_source_and_reduced_mask_dimensions() -> None:
    image = Image.new("RGB", (800, 400), color=(30, 70, 25))
    draw = ImageDraw.Draw(image)
    for center in ((200, 200), (400, 200), (600, 200)):
        x, y = center
        draw.ellipse((x - 14, y - 10, x + 14, y + 10), fill=(220, 180, 80))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    samples = [
        PixelSample(x=x, y=y, label=label)
        for x, y, label in (
            (0.25, 0.5, "grao"),
            (0.5, 0.5, "grao"),
            (0.75, 0.5, "grao"),
            (0.05, 0.05, "fundo"),
            (0.95, 0.05, "fundo"),
            (0.05, 0.95, "fundo"),
        )
    ]

    result = learn_image(buffer.getvalue(), samples)

    assert (result.source_image_width, result.source_image_height) == (800, 400)
    assert (result.mask_width, result.mask_height) == (400, 200)


