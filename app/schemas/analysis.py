from typing import Literal

from pydantic import BaseModel, Field


class DetectionRead(BaseModel):
    class_id: int
    class_name: str
    confidence: float = Field(ge=0, le=1)
    bbox_xyxy: tuple[float, float, float, float]


class ConnectedComponentRead(BaseModel):
    id: int = Field(ge=1)
    area_pixels: int = Field(gt=0)
    x: int = Field(ge=0)
    y: int = Field(ge=0)
    width_pixels: int = Field(gt=0)
    height_pixels: int = Field(gt=0)
    centroid_x: float = Field(ge=0)
    centroid_y: float = Field(ge=0)


class ImageQualityRead(BaseModel):
    sufficient_resolution: bool
    sharpness_score: float = Field(ge=0)
    luminance_mean: float = Field(ge=0, le=255)
    shadow_pixel_ratio: float = Field(ge=0, le=1)
    checks: list[str] = Field(default_factory=list)


class SpatialDistributionRead(BaseModel):
    grid_rows: int = Field(ge=1)
    grid_columns: int = Field(ge=1)
    region_grain_ratios: list[float] = Field(default_factory=list)
    coefficient_of_variation: float | None = Field(default=None, ge=0)
    uniformity_status: str


class SegmentationReliabilityRead(BaseModel):
    threshold_mean_distance: float = Field(ge=0)
    uncertain_pixel_ratio: float = Field(ge=0, le=1)
    inconclusive: bool
    reasons: list[str] = Field(default_factory=list)


class AgronomicIndicatorsRead(BaseModel):
    status: Literal["unavailable"] = "unavailable"
    reason: str = "Requer calibração da área fotografada e parâmetros agronômicos validados."
    grains_per_square_meter: None = None
    grain_density: None = None
    estimated_mass_kg: None = None
    estimated_loss_kg_per_hectare: None = None
    estimated_loss_sacks_per_hectare: None = None
    projected_loss_kg: None = None
    projected_loss_sacks: None = None


class ImageDetectionRead(BaseModel):
    model_name: str
    detections_count: int = Field(ge=0)
    detections: list[DetectionRead]
    classification_overlay_png_base64: str | None = None
    segmentation_mask_png_base64: str | None = None
    component_visualization_png_base64: str | None = None
    components_count: int = Field(default=0, ge=0)
    components: list[ConnectedComponentRead] = Field(default_factory=list)
    source_image_width: int | None = Field(default=None, gt=0)
    source_image_height: int | None = Field(default=None, gt=0)
    mask_width: int | None = Field(default=None, gt=0)
    mask_height: int | None = Field(default=None, gt=0)
    predicted_grain_area_ratio: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description="Proporção de pixels previstos como grão; não é confiança do modelo.",
    )
    review_required: bool = Field(
        default=False,
        description="Alerta heurístico não bloqueante para revisar a segmentação.",
    )
    review_reasons: list[str] = Field(
        default_factory=list,
        description="Motivos explícitos para revisar a máscara.",
    )
    image_quality: ImageQualityRead | None = None
    spatial_distribution: SpatialDistributionRead | None = None
    reliability: SegmentationReliabilityRead | None = None
    measured: dict[str, float | int | str | None] = Field(default_factory=dict)
    calculated: dict[str, float | int | str | None] = Field(default_factory=dict)
    estimated: dict[str, float | int | str | None] = Field(default_factory=dict)
    unavailable: dict[str, str] = Field(default_factory=dict)
    agronomic_indicators: AgronomicIndicatorsRead = Field(
        default_factory=AgronomicIndicatorsRead
    )


class PixelSample(BaseModel):
    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)
    label: Literal["grao", "fundo"]
