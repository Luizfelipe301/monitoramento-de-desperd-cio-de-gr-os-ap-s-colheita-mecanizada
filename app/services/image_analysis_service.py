from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class ImageQualityResult:
    sufficient_resolution: bool
    sharpness_score: float
    luminance_mean: float
    shadow_pixel_ratio: float
    checks: tuple[str, ...]


@dataclass(frozen=True)
class SpatialDistributionResult:
    grid_rows: int
    grid_columns: int
    region_grain_ratios: tuple[float, ...]
    coefficient_of_variation: float | None
    uniformity_status: str


@dataclass(frozen=True)
class ReliabilityResult:
    threshold_mean_distance: float
    uncertain_pixel_ratio: float
    inconclusive: bool
    reasons: tuple[str, ...]


def analyze_image_quality(image: Image.Image) -> ImageQualityResult:
    rgb = np.asarray(image, dtype=np.uint8)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    luminance = float(gray.mean())
    shadow_ratio = float(np.mean(gray < 45))

    sufficient_resolution = image.width >= 320 and image.height >= 256
    checks: list[str] = []
    if not sufficient_resolution:
        checks.append(
            "A resolução é inferior a 320 x 256 pixels; a classificação pode perder detalhes."
        )
    if sharpness < 100:
        checks.append("A imagem apresenta baixa nitidez ou provável desfoque.")
    if luminance < 55:
        checks.append("A iluminação está excessivamente escura.")
    elif luminance > 225:
        checks.append("A iluminação está excessivamente clara; pode haver saturação.")
    if shadow_ratio >= 0.30:
        checks.append("Uma parcela elevada da imagem está em sombras ou regiões muito escuras.")

    return ImageQualityResult(
        sufficient_resolution=sufficient_resolution,
        sharpness_score=sharpness,
        luminance_mean=luminance,
        shadow_pixel_ratio=shadow_ratio,
        checks=tuple(checks),
    )


def analyze_spatial_distribution(mask: np.ndarray) -> SpatialDistributionResult:
    binary = (np.asarray(mask) > 0).astype(np.uint8)
    grid_rows, grid_columns = 3, 3
    row_edges = np.linspace(0, binary.shape[0], grid_rows + 1, dtype=np.int32)
    column_edges = np.linspace(0, binary.shape[1], grid_columns + 1, dtype=np.int32)
    ratios: list[float] = []
    for row_index in range(grid_rows):
        for column_index in range(grid_columns):
            region = binary[
                row_edges[row_index]:row_edges[row_index + 1],
                column_edges[column_index]:column_edges[column_index + 1],
            ]
            ratios.append(float(region.mean()) if region.size else 0.0)

    values = np.asarray(ratios, dtype=np.float64)
    mean = float(values.mean())
    coefficient = float(values.std() / mean) if mean > 0 else None
    if coefficient is None:
        uniformity = "sem_pixels_previstos"
    elif coefficient <= 0.25:
        uniformity = "relativamente_uniforme"
    elif coefficient <= 0.60:
        uniformity = "variacao_moderada"
    else:
        uniformity = "alta_variacao"

    return SpatialDistributionResult(
        grid_rows=grid_rows,
        grid_columns=grid_columns,
        region_grain_ratios=tuple(ratios),
        coefficient_of_variation=coefficient,
        uniformity_status=uniformity,
    )


def analyze_reliability(
    probability: np.ndarray,
    mask: np.ndarray,
    high_coverage: bool,
    quality_checks: tuple[str, ...],
) -> ReliabilityResult:
    probabilities = np.asarray(probability, dtype=np.float32)
    uncertain = float(np.mean(np.abs(probabilities - 0.5) <= 0.05))
    mean_distance = float(np.mean(np.abs(probabilities - 0.5)))
    foreground_ratio = float(np.mean(mask))

    reasons: list[str] = list(quality_checks)
    if uncertain >= 0.20:
        reasons.append(
            "Uma parcela elevada dos pixels ficou próxima do limiar de 0,5; a máscara é incerta nessa região."
        )
    if high_coverage:
        reasons.append(
            "A máscara cobre pelo menos 95% da imagem; revisão é necessária antes de concluir."
        )
    if foreground_ratio <= 0.001:
        reasons.append(
            "Poucos pixels foram classificados como grão; confirme que a cena contém a amostra esperada."
        )

    return ReliabilityResult(
        threshold_mean_distance=mean_distance,
        uncertain_pixel_ratio=uncertain,
        inconclusive=bool(reasons),
        reasons=tuple(reasons),
    )
