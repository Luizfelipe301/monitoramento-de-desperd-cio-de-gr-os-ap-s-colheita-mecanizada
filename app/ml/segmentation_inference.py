from __future__ import annotations

from pathlib import Path
import pickle

import cv2
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as torch_functional

from app.ml.segmentation_dataset import CLASS_NAMES
from app.ml.segmentation_model import SmallSoybeanUNet

GRAIN_CLASS_IDS = (1, 2)


def load_segmentation_model(
    checkpoint_path: Path,
) -> tuple[SmallSoybeanUNet, torch.device, int]:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint não encontrado: {checkpoint_path}")
    try:
        checkpoint = torch.load(
            checkpoint_path, map_location="cpu", weights_only=True
        )
    except (
        OSError,
        EOFError,
        pickle.UnpicklingError,
        RuntimeError,
        ValueError,
    ) as error:
        raise ValueError("Não foi possível carregar os pesos de segmentação.") from error

    class_names = (
        checkpoint.get("class_names") if isinstance(checkpoint, dict) else None
    )
    if not isinstance(class_names, (list, tuple)) or tuple(class_names) != CLASS_NAMES:
        raise ValueError("Os pesos não correspondem às quatro classes esperadas.")
    image_size = checkpoint.get("image_size")
    state_dict = checkpoint.get("model_state_dict")
    if (
        not isinstance(image_size, int)
        or image_size < 32
        or not isinstance(state_dict, dict)
    ):
        raise ValueError("O checkpoint está incompleto ou inválido.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SmallSoybeanUNet(class_count=len(CLASS_NAMES))
    try:
        model.load_state_dict(state_dict)
    except RuntimeError as error:
        raise ValueError("A arquitetura dos pesos não corresponde ao modelo.") from error
    model.to(device)
    model.eval()
    return model, device, image_size


def resize_model_input(image: Image.Image, image_size: int) -> Image.Image:
    target_height = round(image_size * 0.8)
    if target_height < 32:
        raise ValueError("O tamanho vertical do modelo precisa ser pelo menos 32 pixels.")
    return image.resize(
        (image_size, target_height),
        Image.Resampling.BILINEAR,
    )


def predict_grain_probability(
    image: Image.Image,
    model: SmallSoybeanUNet,
    device: torch.device,
    image_size: int,
) -> np.ndarray:
    model_image = resize_model_input(image, image_size)
    pixels = np.asarray(model_image, dtype=np.float32) / 255
    model_input = torch.from_numpy(np.transpose(pixels, (2, 0, 1)).copy())
    model_input = model_input.unsqueeze(0).to(device)
    with torch.inference_mode():
        probabilities = torch_functional.softmax(model(model_input), dim=1)[0]
        grain_probability = probabilities[list(GRAIN_CLASS_IDS)].sum(dim=0)
    restored = cv2.resize(
        grain_probability.cpu().numpy(),
        image.size,
        interpolation=cv2.INTER_LINEAR,
    )
    return np.clip(restored, 0, 1)
