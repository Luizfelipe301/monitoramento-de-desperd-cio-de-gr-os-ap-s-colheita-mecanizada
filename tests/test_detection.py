from io import BytesIO
from pathlib import Path

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from PIL import Image

from app.controllers import analysis_controller
from app.core.dependencies import get_current_tenant_user
from app.main import app
from app.schemas.analysis import DetectionRead, ImageDetectionRead
from app.services import detection_service


class FakeTensor:
    def __init__(self, values: list[object]) -> None:
        self.values = values

    def cpu(self) -> "FakeTensor":
        return self

    def tolist(self) -> list[object]:
        return self.values


class FakeBoxes:
    def __init__(self) -> None:
        self.cls = FakeTensor([0])
        self.conf = FakeTensor([0.91])
        self.xyxy = FakeTensor([[1.0, 2.0, 8.0, 9.0]])


class FakePrediction:
    boxes = FakeBoxes()
    names = {0: "grao"}


class FakeModel:
    def predict(self, source: Image.Image, conf: float, verbose: bool) -> list[FakePrediction]:
        assert source.mode == "RGB"
        assert conf == pytest.approx(0.6)
        assert verbose is False
        return [FakePrediction()]


def _png_bytes() -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (10, 10)).save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture
def reset_cached_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(detection_service, "_MODEL", None)
    monkeypatch.setattr(detection_service, "_MODEL_PATH", None)


def test_detection_uses_configured_model_and_returns_raw_boxes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reset_cached_model: None
) -> None:
    model_path = tmp_path / "grain-detector.pt"
    model_path.write_bytes(b"test weights")
    model = FakeModel()
    monkeypatch.setattr(detection_service, "YOLO_MODEL_PATH", str(model_path))
    monkeypatch.setattr(detection_service, "YOLO_CONFIDENCE", 0.6)
    monkeypatch.setattr(detection_service, "_load_model", lambda _path: model)

    result = detection_service.detect_image(_png_bytes())

    assert result.model_name == "grain-detector.pt"
    assert result.detections_count == 1
    assert result.detections[0].class_name == "grao"
    assert result.detections[0].confidence == pytest.approx(0.91)
    assert result.detections[0].bbox_xyxy == (1.0, 2.0, 8.0, 9.0)


def test_detection_requires_a_configured_weights_file(
    monkeypatch: pytest.MonkeyPatch, reset_cached_model: None
) -> None:
    monkeypatch.setattr(detection_service, "YOLO_MODEL_PATH", "")

    with pytest.raises(HTTPException) as error:
        detection_service.detect_image(_png_bytes())

    assert error.value.status_code == 503


def test_detection_rejects_invalid_and_oversized_images(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(detection_service, "MAX_IMAGE_UPLOAD_BYTES", 2)

    with pytest.raises(HTTPException) as oversized_error:
        detection_service.detect_image(b"abc")
    assert oversized_error.value.status_code == 413

    monkeypatch.setattr(detection_service, "MAX_IMAGE_UPLOAD_BYTES", 1024)
    with pytest.raises(HTTPException) as invalid_error:
        detection_service.detect_image(b"not an image")
    assert invalid_error.value.status_code == 422


def test_detection_route_requires_authentication() -> None:
    client = TestClient(app)

    response = client.post(
        "/api/v1/analyses/detect",
        files={"image": ("sample.png", _png_bytes(), "image/png")},
    )

    assert response.status_code == 401


def test_detection_route_returns_the_inference_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected = ImageDetectionRead(
        model_name="grain-detector.pt",
        detections_count=1,
        detections=[
            DetectionRead(
                class_id=0,
                class_name="grao",
                confidence=0.91,
                bbox_xyxy=(1, 2, 8, 9),
            )
        ],
    )
    monkeypatch.setitem(app.dependency_overrides, get_current_tenant_user, lambda: object())

    def detect_stub(image_data: bytes) -> ImageDetectionRead:
        assert image_data == _png_bytes()
        return expected

    monkeypatch.setattr(analysis_controller, "detect_image", detect_stub)
    client = TestClient(app)
    response = client.post(
        "/api/v1/analyses/detect",
        files={"image": ("sample.png", _png_bytes(), "image/png")},
    )

    assert response.status_code == 200
    assert response.json()["detections_count"] == 1
    assert response.json()["detections"][0]["class_name"] == "grao"
