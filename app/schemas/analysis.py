from pydantic import BaseModel, Field


class DetectionRead(BaseModel):
    class_id: int
    class_name: str
    confidence: float = Field(ge=0, le=1)
    bbox_xyxy: tuple[float, float, float, float]


class ImageDetectionRead(BaseModel):
    model_name: str
    detections_count: int = Field(ge=0)
    detections: list[DetectionRead]
