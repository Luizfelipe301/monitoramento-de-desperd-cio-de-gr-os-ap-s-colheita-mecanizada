from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image

from app.experiments.finetune_stover_negatives import (
    BalancedMixedBatchSampler,
    StoverNegativeDataset,
    _aspect_preserving_size,
)


def test_balanced_sampler_includes_all_negatives_once_at_6_25_percent() -> None:
    sampler = BalancedMixedBatchSampler(
        positive_count=560,
        negative_count=40,
        batch_size=16,
        seed=42,
    )
    batches = list(sampler)

    assert len(batches) == 40
    assert all(len(batch) == 16 for batch in batches)
    assert all(sum(index >= 560 for index in batch) == 1 for batch in batches)
    assert sum(
        sum(index >= 560 for index in batch) for batch in batches
    ) == 40
    assert {index for batch in batches for index in batch if index < 560} == set(
        range(560)
    )


def test_stover_dataset_preserves_aspect_ratio_and_maps_masks_to_background(
    tmp_path: Path,
) -> None:
    image_directory = tmp_path / "images"
    mask_directory = tmp_path / "masks"
    image_directory.mkdir()
    mask_directory.mkdir()
    Image.new("RGB", (40, 40), color=(100, 80, 60)).save(
        image_directory / "500330.jpg"
    )
    Image.new("RGB", (40, 40), color=(0, 0, 0)).save(
        mask_directory / "500330.png"
    )
    dataset = StoverNegativeDataset(
        image_directory,
        mask_directory,
        ["500330"],
        image_size=40,
    )

    image, labels = dataset[0]

    assert _aspect_preserving_size(1024, 1024, 320, 256) == (256, 256)
    assert image.shape == (3, 32, 40)
    assert image.dtype == torch.float32
    assert labels.shape == (32, 40)
    assert labels.dtype == torch.int64
    assert torch.count_nonzero(labels) == 0
