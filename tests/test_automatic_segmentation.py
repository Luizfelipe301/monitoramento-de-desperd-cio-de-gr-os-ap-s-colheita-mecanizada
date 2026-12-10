import base64
from io import BytesIO
from html.parser import HTMLParser
from pathlib import Path
import re

import numpy as np
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
import torch

from app.controllers import analysis_controller
from app.core.dependencies import get_current_tenant_user
from app.main import app
from app.schemas.analysis import ImageDetectionRead
from app.services import automatic_segmentation_service
from app.services.image_analysis_service import (
    analyze_image_quality,
    analyze_reliability,
    analyze_spatial_distribution,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _image_bytes(image: Image.Image) -> bytes:
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _soybean_scene(background: str) -> Image.Image:
    size = (320, 256)
    if background == "soil":
        rng = np.random.default_rng(42)
        pixels = np.empty((size[1], size[0], 3), dtype=np.uint8)
        pixels[:] = (96, 73, 48)
        noise = rng.integers(-18, 19, size=(size[1], size[0], 1), dtype=np.int16)
        pixels = np.clip(pixels.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        image = Image.fromarray(pixels)
    else:
        image = Image.new("RGB", size, (248, 248, 244))
    draw = ImageDraw.Draw(image)
    for center_x, center_y in ((70, 70), (155, 75), (240, 80), (90, 175), (195, 175)):
        draw.ellipse(
            (center_x - 22, center_y - 15, center_x + 22, center_y + 15),
            fill=(221, 185, 111),
            outline=(130, 100, 60),
            width=2,
        )
    return image


@pytest.mark.parametrize(
    ("background", "resolution"),
    [
        ("white", (320, 256)),
        ("soil", (320, 256)),
        ("soil", (640, 512)),
    ],
)
def test_automatic_inference_returns_full_resolution_visuals_for_varied_scenes(
    background: str, resolution: tuple[int, int]
) -> None:
    image = _soybean_scene(background).resize(resolution)
    result = automatic_segmentation_service.segment_automatically(
        _image_bytes(image)
    )

    assert result.model_name.startswith("U-Net semântico MOQPA")
    assert result.classification_overlay_png_base64
    assert result.segmentation_mask_png_base64
    assert result.component_visualization_png_base64
    assert result.components_count == len(result.components)
    assert (result.source_image_width, result.source_image_height) == resolution
    assert (result.mask_width, result.mask_height) == resolution
    with Image.open(
        BytesIO(base64.b64decode(result.segmentation_mask_png_base64))
    ) as mask:
        assert mask.size == resolution
        assert mask.mode == "RGB"
        mask_pixels = np.asarray(mask).reshape(-1, 3)
        mask_colors = {tuple(pixel) for pixel in mask_pixels}
        assert (0, 0, 0) in mask_colors
        assert (56, 214, 139) in mask_colors
    with Image.open(
        BytesIO(base64.b64decode(result.classification_overlay_png_base64))
    ) as overlay:
        assert overlay.mode == "RGBA"
        assert overlay.size == resolution
        overlay_pixels = np.asarray(overlay)
        assert np.any(overlay_pixels[:, :, 3] == 128)
        assert np.any(overlay_pixels[:, :, 3] == 0)


def test_automatic_inference_rejects_invalid_image_before_model_loading() -> None:
    with pytest.raises(HTTPException) as error:
        automatic_segmentation_service.segment_automatically(b"not an image")

    assert error.value.status_code == 422


def test_image_quality_and_spatial_indicators_are_measurable() -> None:
    image = _soybean_scene("soil")
    quality = analyze_image_quality(image)
    mask = np.zeros((image.height, image.width), dtype=np.uint8)
    mask[20:80, 20:100] = 1

    spatial = analyze_spatial_distribution(mask)

    assert quality.sufficient_resolution is True
    assert quality.sharpness_score >= 0
    assert 0 <= quality.shadow_pixel_ratio <= 1
    assert len(spatial.region_grain_ratios) == 9
    assert spatial.uniformity_status in {
        "sem_pixels_previstos",
        "relativamente_uniforme",
        "variacao_moderada",
        "alta_variacao",
    }


def test_uncertain_probability_is_reported_as_inconclusive_not_confidence() -> None:
    probability = np.full((32, 32), 0.5, dtype=np.float32)
    mask = np.ones((32, 32), dtype=np.uint8)

    reliability = analyze_reliability(
        probability,
        mask,
        high_coverage=True,
        quality_checks=("baixa nitidez",),
    )

    assert reliability.uncertain_pixel_ratio == 1
    assert reliability.inconclusive is True
    assert len(reliability.reasons) >= 3


def test_segment_result_separates_measured_calculated_estimated_and_unavailable() -> None:
    result = automatic_segmentation_service.segment_automatically(
        _image_bytes(_soybean_scene("soil"))
    )

    assert result.measured["grain_pixel_count"] is not None
    assert result.calculated["components_count"] == len(result.components)
    assert result.estimated["grains_count"] is None
    assert "agronomic_calibration" in result.unavailable
    assert result.image_quality is not None
    assert result.spatial_distribution is not None
    assert result.reliability is not None


def test_missing_weights_fail_explicitly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        automatic_segmentation_service, "SOYBEAN_SEGMENTATION_MODEL_PATH", ""
    )

    with pytest.raises(HTTPException) as error:
        automatic_segmentation_service.segment_automatically(_image_bytes(_soybean_scene("white")))

    assert error.value.status_code == 503


def test_model_runtime_failure_is_reported_as_service_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class BrokenModel(torch.nn.Module):
        def forward(self, inputs: torch.Tensor) -> torch.Tensor:
            assert inputs.ndim == 4
            raise RuntimeError("model failure")

    monkeypatch.setattr(
        automatic_segmentation_service,
        "_get_model",
        lambda: (BrokenModel(), torch.device("cpu"), 64),
    )

    with pytest.raises(HTTPException) as error:
        automatic_segmentation_service.segment_automatically(
            _image_bytes(_soybean_scene("white"))
        )

    assert error.value.status_code == 503
    assert "não conseguiu processar" in error.value.detail


@pytest.mark.parametrize(
    ("foreground_ratio", "review_expected"),
    [(0.9499, False), (0.95, True)],
)
def test_high_foreground_coverage_is_reported_as_a_review_warning(
    monkeypatch: pytest.MonkeyPatch,
    foreground_ratio: float,
    review_expected: bool,
) -> None:
    image = _soybean_scene("soil")
    pixel_count = image.width * image.height
    foreground_count = round(pixel_count * foreground_ratio)
    probability = np.zeros((image.height, image.width), dtype=np.float32)
    probability.ravel()[:foreground_count] = 1

    def predict_stub(
        source: Image.Image,
        model: torch.nn.Module,
        device: torch.device,
        image_size: int,
    ) -> np.ndarray:
        assert source.size == image.size
        assert isinstance(model, torch.nn.Module)
        assert device.type == "cpu"
        assert image_size == 64
        return probability

    monkeypatch.setattr(
        automatic_segmentation_service,
        "_get_model",
        lambda: (torch.nn.Identity(), torch.device("cpu"), 64),
    )
    monkeypatch.setattr(
        automatic_segmentation_service,
        "predict_grain_probability",
        predict_stub,
    )

    result = automatic_segmentation_service.segment_automatically(_image_bytes(image))

    assert result.predicted_grain_area_ratio == foreground_count / pixel_count
    assert result.review_required is review_expected
    assert bool(result.review_reasons) is review_expected
    assert result.detections == []
    assert result.detections_count == 0


def test_automatic_route_needs_no_manual_samples_and_old_route_is_removed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected = ImageDetectionRead(
        model_name="U-Net semântico MOQPA",
        detections_count=0,
        detections=[],
        classification_overlay_png_base64="b3ZlcmxheQ==",
        segmentation_mask_png_base64="bWFzaw==",
        component_visualization_png_base64="Y29tcG9uZW50cw==",
        components_count=0,
        components=[],
        source_image_width=320,
        source_image_height=256,
        mask_width=320,
        mask_height=256,
    )
    monkeypatch.setitem(
        app.dependency_overrides, get_current_tenant_user, lambda: object()
    )

    def segment_stub(image_data: bytes) -> ImageDetectionRead:
        assert image_data == _image_bytes(_soybean_scene("white"))
        return expected

    monkeypatch.setattr(
        analysis_controller, "segment_automatically", segment_stub
    )
    client = TestClient(app)
    response = client.post(
        "/api/v1/analyses/segment",
        files={"image": ("soybean.png", _image_bytes(_soybean_scene("white")), "image/png")},
    )

    assert response.status_code == 200
    assert response.json()["components_count"] == 0
    assert response.json()["segmentation_mask_png_base64"] == "bWFzaw=="
    assert client.post(
        "/api/v1/analyses/learn",
        files={"image": ("soybean.png", _image_bytes(_soybean_scene("white")), "image/png")},
    ).status_code == 404


class _IdCollector(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.ids: set[str] = set()
        self.tags: set[str] = set()

    def handle_starttag(
        self, tag: str, attributes: list[tuple[str, str | None]]
    ) -> None:
        self.tags.add(tag)
        self.ids.update(value for name, value in attributes if name == "id" and value)


def test_scanner_has_no_manual_marking_and_every_required_element_exists() -> None:
    html = (PROJECT_ROOT / "app" / "static" / "index.html").read_text(
        encoding="utf-8"
    )
    script = (PROJECT_ROOT / "app" / "static" / "scanner.js").read_text(
        encoding="utf-8"
    )
    parser = _IdCollector()
    parser.feed(html)
    required_ids = set(re.findall(r'requireElement\("#([^"]+)"\)', script))

    assert required_ids <= parser.ids
    assert "button" in parser.tags
    assert script.count("document.querySelector(") == 1
    for removed_text in (
        "trainingSamples",
        "recordTrainingSample",
        "grainLabelButton",
        "backgroundLabelButton",
        "sampleCounts",
        "/analyses/learn",
        "Marcar grão",
        "Marcar fundo",
    ):
        assert removed_text not in script
        assert removed_text not in html
    assert "Analisar imagem" in html
    assert "/analyses/segment" in script
    assert 'requireElement("#reviewNotice")' in script
    assert "result.review_required" in script
    assert "Cannot set properties of null" not in script
