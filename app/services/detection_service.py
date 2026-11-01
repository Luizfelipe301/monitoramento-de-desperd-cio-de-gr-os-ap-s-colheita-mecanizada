from collections.abc import Mapping, Sequence
from http import HTTPStatus
from io import BytesIO
from pathlib import Path
from threading import Lock
from typing import Protocol, cast

from fastapi import HTTPException
from PIL import Image, UnidentifiedImageError

from app.core.config import PROJECT_ROOT, YOLO_CONFIDENCE, YOLO_MODEL_PATH
from app.schemas.analysis import DetectionRead, ImageDetectionRead

MAX_IMAGE_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000
ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}


class TensorData(Protocol):
    def cpu(self) -> "TensorData": ...

    def tolist(self) -> list[object]: ...


class DetectionBoxes(Protocol):
    cls: TensorData
    conf: TensorData
    xyxy: TensorData


class PredictionResult(Protocol):
    boxes: DetectionBoxes | None
    names: Mapping[int, str]


class YoloPredictor(Protocol):
    def predict(
        self, source: Image.Image, conf: float, verbose: bool
    ) -> Sequence[PredictionResult]: ...


_MODEL_LOCK = Lock()
_MODEL: YoloPredictor | None = None
_MODEL_PATH: Path | None = None


def _resolve_model_path() -> Path:
    if not YOLO_MODEL_PATH:
        raise HTTPException(
            status_code=HTTPStatus.SERVICE_UNAVAILABLE,
            detail="Configure YOLO_MODEL_PATH com o caminho dos pesos treinados.",
        )
    path = Path(YOLO_MODEL_PATH)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    path = path.resolve()
    if not path.is_file():
        raise HTTPException(
            status_code=HTTPStatus.SERVICE_UNAVAILABLE,
            detail="O arquivo configurado em YOLO_MODEL_PATH não foi encontrado.",
        )
    return path


def _load_model(path: Path) -> YoloPredictor:
    try:
        from ultralytics import YOLO
    except ImportError as error:
        raise HTTPException(
            status_code=HTTPStatus.SERVICE_UNAVAILABLE,
            detail="A dependência ultralytics não está instalada.",
        ) from error
    return cast(YoloPredictor, YOLO(str(path)))


def _get_model(path: Path) -> YoloPredictor:
    global _MODEL, _MODEL_PATH
    if _MODEL is None or _MODEL_PATH != path:
        _MODEL = _load_model(path)
        _MODEL_PATH = path
    return _MODEL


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


def _numeric_values(values: list[object], field_name: str) -> list[float]:
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in values):
        raise RuntimeError(f"O modelo retornou valores inválidos em {field_name}.")
    return [float(value) for value in values]


def _detections(result: PredictionResult) -> list[DetectionRead]:
    boxes = result.boxes
    if boxes is None:
        return []

    class_ids = _numeric_values(boxes.cls.cpu().tolist(), "classes")
    confidences = _numeric_values(boxes.conf.cpu().tolist(), "confianças")
    coordinates = boxes.xyxy.cpu().tolist()
    if len(class_ids) != len(confidences) or len(class_ids) != len(coordinates):
        raise RuntimeError("O modelo retornou quantidades inconsistentes de detecções.")

    detections = []
    for class_id, confidence, coordinate in zip(class_ids, confidences, coordinates):
        if not isinstance(coordinate, list) or len(coordinate) != 4:
            raise RuntimeError("O modelo retornou uma caixa delimitadora inválida.")
        values = _numeric_values(coordinate, "coordenadas")
        integer_class_id = int(class_id)
        detections.append(
            DetectionRead(
                class_id=integer_class_id,
                class_name=result.names.get(integer_class_id, str(integer_class_id)),
                confidence=confidence,
                bbox_xyxy=(values[0], values[1], values[2], values[3]),
            )
        )
    return detections


def detect_image(image_data: bytes) -> ImageDetectionRead:
    image = _decode_image(image_data)
    model_path = _resolve_model_path()
    with _MODEL_LOCK:
        model = _get_model(model_path)
        results = model.predict(source=image, conf=YOLO_CONFIDENCE, verbose=False)

    detections = _detections(results[0]) if results else []
    return ImageDetectionRead(
        model_name=model_path.name,
        detections_count=len(detections),
        detections=detections,
    )
