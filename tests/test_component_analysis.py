import numpy as np
import pytest

from app.services.component_analysis import (
    analyze_binary_mask,
    draw_component_annotations,
)


def test_analyzes_single_component_area_dimensions_and_centroid() -> None:
    mask = np.zeros((10, 12), dtype=np.uint8)
    mask[2:5, 3:7] = 255

    result = analyze_binary_mask(mask, min_area_pixels=1)

    assert result.width == 12
    assert result.height == 10
    assert len(result.components) == 1
    component = result.components[0]
    assert component.id == 1
    assert component.area_pixels == 12
    assert (component.x, component.y) == (3, 2)
    assert (component.width_pixels, component.height_pixels) == (4, 3)
    assert (component.centroid_x, component.centroid_y) == (4.5, 3.0)


def test_identifies_multiple_separated_components_in_stable_order() -> None:
    mask = np.zeros((20, 20), dtype=np.uint8)
    mask[1:4, 1:4] = 1
    mask[1:5, 10:14] = 1
    mask[12:16, 2:7] = 1

    result = analyze_binary_mask(mask, min_area_pixels=4)

    assert len(result.components) == 3
    assert [component.id for component in result.components] == [1, 2, 3]
    assert [component.area_pixels for component in result.components] == [9, 16, 20]


def test_configurable_minimum_area_filters_small_objects() -> None:
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[1, 1] = 1
    mask[4:6, 4:6] = 1

    result = analyze_binary_mask(mask, min_area_pixels=2)

    assert len(result.components) == 1
    assert result.components[0].area_pixels == 4
    assert (result.components[0].x, result.components[0].y) == (4, 4)


def test_noise_pixels_below_default_area_are_discarded() -> None:
    mask = np.zeros((20, 20), dtype=np.uint8)
    mask[2:8, 2:8] = 1
    mask[12, 12] = 1
    mask[12, 15] = 1
    mask[15, 12] = 1

    result = analyze_binary_mask(mask)

    assert len(result.components) == 1
    assert result.components[0].area_pixels == 36


def test_touching_objects_remain_one_component() -> None:
    mask = np.zeros((12, 12), dtype=np.uint8)
    mask[3:8, 2:6] = 1
    mask[3:8, 6:10] = 1

    result = analyze_binary_mask(mask, min_area_pixels=1)

    assert len(result.components) == 1
    assert result.components[0].area_pixels == 40


def test_component_visualization_draws_contour_and_identifier() -> None:
    mask = np.zeros((30, 30), dtype=np.uint8)
    mask[5:25, 5:25] = 1
    image = np.zeros((30, 30, 3), dtype=np.uint8)
    analysis = analyze_binary_mask(mask, min_area_pixels=1)

    annotated = draw_component_annotations(image, analysis)
    pixels = annotated.reshape(-1, 3)

    assert np.any(np.all(pixels > 200, axis=1))
    assert np.any((pixels[:, 0] < 30) & (pixels[:, 1] > 200) & (pixels[:, 2] > 200))


@pytest.mark.parametrize(
    ("mask", "min_area_pixels", "connectivity"),
    [
        (np.zeros((0, 4), dtype=np.uint8), 1, 8),
        (np.zeros((4, 4, 3), dtype=np.uint8), 1, 8),
        (np.zeros((4, 4), dtype=np.uint8), 0, 8),
        (np.zeros((4, 4), dtype=np.uint8), 1, 6),
    ],
)
def test_rejects_invalid_mask_or_component_parameters(
    mask: np.ndarray, min_area_pixels: int, connectivity: int
) -> None:
    with pytest.raises(ValueError):
        analyze_binary_mask(
            mask,
            min_area_pixels=min_area_pixels,
            connectivity=connectivity,
        )
