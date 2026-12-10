import random
import re
from pathlib import Path
from typing import NamedTuple, Sequence

import numpy as np
from PIL import Image
from torch.utils.data import Dataset


CLASS_NAMES = ("fundo", "grao_quebrado", "grao_intacto", "impureza")
SOURCE_ID_PATTERN = re.compile(r"^\d{6}$")
MASK_BACKGROUND_THRESHOLD = 64


class DatasetSplits(NamedTuple):
    train: list[str]
    val: list[str]
    test: list[str]


def validate_voc_dataset(dataset_root: Path) -> list[str]:
    dataset_root = dataset_root.resolve()
    image_directory = dataset_root / "JPEGImages"
    mask_directory = dataset_root / "SegmentationClass"
    all_ids_path = dataset_root / "ImageSets" / "Segmentation" / "all.txt"
    if not all_ids_path.is_file():
        raise ValueError(f"Lista all.txt não encontrada: {all_ids_path}")

    image_ids = all_ids_path.read_text(encoding="utf-8").split()
    if not image_ids or len(image_ids) != len(set(image_ids)):
        raise ValueError("A lista all.txt deve conter IDs únicos de imagens.")
    if any(SOURCE_ID_PATTERN.fullmatch(image_id) is None for image_id in image_ids):
        raise ValueError("Os IDs do dataset devem conter seis dígitos.")

    for image_id in image_ids:
        image_path = image_directory / f"{image_id}.jpg"
        mask_path = mask_directory / f"{image_id}.png"
        if not image_path.is_file():
            raise ValueError(f"Imagem não encontrada: {image_path}")
        if not mask_path.is_file():
            raise ValueError(f"Máscara não encontrada: {mask_path}")
        try:
            with Image.open(image_path) as image, Image.open(mask_path) as mask:
                if image.size != mask.size:
                    raise ValueError(
                        f"Imagem e máscara têm dimensões diferentes: {image_path} e {mask_path}"
                    )
                image.verify()
                mask.verify()
        except (OSError, Image.DecompressionBombError) as error:
            raise ValueError(f"Imagem ou máscara inválida para o ID {image_id}.") from error

    return sorted(image_ids)


def split_by_source(
    image_ids: Sequence[str], seed: int = 42
) -> DatasetSplits:
    if len(image_ids) < 3:
        raise ValueError("O dataset precisa de pelo menos três imagens-fonte.")

    ids_by_source: dict[str, list[str]] = {}
    for image_id in image_ids:
        if SOURCE_ID_PATTERN.fullmatch(image_id) is None:
            raise ValueError(f"ID de imagem inválido: {image_id}")
        ids_by_source.setdefault(image_id[:4], []).append(image_id)

    source_ids = sorted(ids_by_source)
    if len(source_ids) < 3:
        raise ValueError("O dataset precisa de pelo menos três famílias de imagens-fonte.")
    random.Random(seed).shuffle(source_ids)
    test_count = max(1, round(len(source_ids) * 0.15))
    val_count = max(1, round(len(source_ids) * 0.15))
    train_count = len(source_ids) - test_count - val_count
    if train_count < 1:
        raise ValueError("Não há famílias suficientes para separar treino, validação e teste.")

    source_splits = (
        source_ids[:train_count],
        source_ids[train_count : train_count + val_count],
        source_ids[train_count + val_count :],
    )
    return DatasetSplits(
        *[
            sorted(
                image_id
                for source_id in split
                for image_id in ids_by_source[source_id]
            )
            for split in source_splits
        ]
    )


def mask_to_labels(mask: Image.Image) -> np.ndarray:
    pixels = np.asarray(mask.convert("RGB"), dtype=np.uint8)
    if np.any(pixels[:, :, 2] != 0):
        raise ValueError("Máscara contém valores inesperados no canal azul.")

    red = pixels[:, :, 0] >= MASK_BACKGROUND_THRESHOLD
    green = pixels[:, :, 1] >= MASK_BACKGROUND_THRESHOLD
    labels = np.zeros(red.shape, dtype=np.uint8)
    labels[~red & green] = 2
    labels[red & ~green] = 1
    labels[red & green] = 3
    return labels


class SoybeanSegmentationDataset(Dataset[tuple[object, object]]):
    def __init__(
        self,
        dataset_root: Path,
        image_ids: Sequence[str],
        image_size: int = 320,
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        if image_size < 32:
            raise ValueError("image_size deve ser pelo menos 32.")
        self.dataset_root = dataset_root.resolve()
        self.image_ids = list(image_ids)
        self.image_size = image_size
        self.image_directory = self.dataset_root / "JPEGImages"
        self.mask_directory = self.dataset_root / "SegmentationClass"
        self.augment = augment
        self.seed = seed

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, index: int) -> tuple[object, object]:
        import torch

        image_id = self.image_ids[index]
        image_path = self.image_directory / f"{image_id}.jpg"
        mask_path = self.mask_directory / f"{image_id}.png"
        target_width = self.image_size
        target_height = round(self.image_size * 0.8)
        with Image.open(image_path) as source_image:
            image = source_image.convert("RGB").resize(
                (target_width, target_height), Image.Resampling.BILINEAR
            )
        with Image.open(mask_path) as source_mask:
            labels = mask_to_labels(source_mask)
        label_image = Image.fromarray(labels, mode="L").resize(
            (target_width, target_height), Image.Resampling.NEAREST
        )

        if self.augment:
            augmentation_rng = random.Random(self.seed + index)
            if augmentation_rng.random() < 0.5:
                image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                label_image = label_image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if augmentation_rng.random() < 0.5:
                image = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
                label_image = label_image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            if augmentation_rng.random() < 0.35:
                pixels = np.asarray(image, dtype=np.uint8)
                sigma = augmentation_rng.uniform(0.2, 0.8)
                import cv2
                pixels = cv2.GaussianBlur(pixels, (3, 3), sigma)
                image = Image.fromarray(pixels)
            if augmentation_rng.random() < 0.65:
                factor = augmentation_rng.uniform(0.78, 1.22)
                pixels = np.asarray(image, dtype=np.float32)
                mean = pixels.mean(axis=(0, 1), keepdims=True)
                pixels = np.clip((pixels - mean) * factor + mean, 0, 255)
                image = Image.fromarray(pixels.astype(np.uint8))

        image_array = np.asarray(image, dtype=np.float32) / 255
        image_array = np.transpose(image_array, (2, 0, 1)).copy()
        label_array = np.asarray(label_image, dtype=np.int64).copy()
        return torch.from_numpy(image_array), torch.from_numpy(label_array)
