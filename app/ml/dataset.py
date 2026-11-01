from collections.abc import Mapping
from hashlib import sha256
from math import isfinite
from pathlib import Path
from typing import Any

import yaml
from PIL import Image, UnidentifiedImageError

from app.core.config import PROJECT_ROOT

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
DATASET_SPLITS = ("train", "val", "test")


def _read_dataset_config(config_path: Path) -> dict[str, Any]:
    try:
        content = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ValueError(f"Arquivo YAML inválido: {config_path}") from error
    if not isinstance(content, dict):
        raise ValueError(f"A configuração do dataset deve ser um mapa YAML: {config_path}")
    return content


def _dataset_root(config: Mapping[str, Any]) -> Path:
    root_value = config.get("path")
    if not isinstance(root_value, str) or not root_value.strip():
        raise ValueError("Defina `path` com a raiz do dataset no YAML.")
    root = Path(root_value)
    if not root.is_absolute():
        root = PROJECT_ROOT / root
    return root.resolve()


def _validate_class_names(config: Mapping[str, Any]) -> None:
    names = config.get("names")
    if isinstance(names, list):
        normalized_names = {index: name for index, name in enumerate(names)}
    elif isinstance(names, dict):
        try:
            normalized_names = {int(class_id): name for class_id, name in names.items()}
        except (TypeError, ValueError) as error:
            raise ValueError("Os IDs em `names` devem ser inteiros começando em zero.") from error
    else:
        raise ValueError("Defina `names` como lista ou mapa de classes no YAML.")

    if normalized_names != {0: "grao_soja"}:
        raise ValueError("O primeiro modelo deve usar apenas a classe 0: `grao_soja`.")


def _image_files(directory: Path, split: str) -> list[Path]:
    if not directory.is_dir():
        raise ValueError(f"Diretório de imagens de {split} não encontrado: {directory}")
    files = sorted(
        path
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not files:
        raise ValueError(f"Nenhuma imagem encontrada no conjunto {split}: {directory}")
    return files


def _image_hash(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as image_file:
        for chunk in iter(lambda: image_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_image(path: Path) -> None:
    try:
        with Image.open(path) as image:
            image.verify()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise ValueError(f"Imagem inválida ou corrompida: {path}") from error


def _validate_label_file(path: Path) -> None:
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"Anotação YOLO inválida em {path}:{line_number}; esperados 5 campos.")
        if fields[0] != "0":
            raise ValueError(f"A classe em {path}:{line_number} deve ser 0 (`grao_soja`).")
        try:
            x_center, y_center, width, height = (float(value) for value in fields[1:])
        except ValueError as error:
            raise ValueError(f"Coordenadas não numéricas em {path}:{line_number}.") from error
        if not all(isfinite(value) for value in (x_center, y_center, width, height)):
            raise ValueError(f"Coordenadas não finitas em {path}:{line_number}.")
        if width <= 0 or height <= 0:
            raise ValueError(f"Largura e altura devem ser positivas em {path}:{line_number}.")
        if not all(0 <= value <= 1 for value in (x_center, y_center, width, height)):
            raise ValueError(f"Coordenadas devem estar normalizadas entre 0 e 1 em {path}:{line_number}.")
        if x_center - width / 2 < 0 or x_center + width / 2 > 1:
            raise ValueError(f"A caixa ultrapassa a imagem horizontalmente em {path}:{line_number}.")
        if y_center - height / 2 < 0 or y_center + height / 2 > 1:
            raise ValueError(f"A caixa ultrapassa a imagem verticalmente em {path}:{line_number}.")


def validate_dataset(config_path: Path) -> tuple[Path, dict[str, Any]]:
    config_path = config_path.resolve()
    if not config_path.is_file():
        raise ValueError(f"Configuração do dataset não encontrada: {config_path}")

    config = _read_dataset_config(config_path)
    _validate_class_names(config)
    dataset_root = _dataset_root(config)
    if not dataset_root.is_dir():
        raise ValueError(f"Raiz do dataset não encontrada: {dataset_root}")

    image_hashes: dict[str, str] = {}
    resolved_splits: dict[str, str] = {}
    for split in DATASET_SPLITS:
        image_directory = dataset_root / "images" / split
        label_directory = dataset_root / "labels" / split
        if not label_directory.is_dir():
            raise ValueError(f"Diretório de anotações de {split} não encontrado: {label_directory}")
        images = _image_files(image_directory, split)
        for image_path in images:
            _validate_image(image_path)
            relative_image_path = image_path.relative_to(image_directory)
            label_path = label_directory / relative_image_path.with_suffix(".txt")
            if not label_path.is_file():
                raise ValueError(
                    f"Anotação ausente para {image_path}; crie um .txt vazio se não houver grão."
                )
            _validate_label_file(label_path)
            digest = _image_hash(image_path)
            if digest in image_hashes:
                raise ValueError(
                    f"Imagem duplicada no dataset: {image_hashes[digest]} e {image_path}; "
                    "remova a cópia para evitar viés na avaliação."
                )
            image_hashes[digest] = str(image_path)
        resolved_splits[split] = str(image_directory.resolve())

    resolved_config = dict(config)
    resolved_config["path"] = str(dataset_root)
    resolved_config.update(resolved_splits)
    return dataset_root, resolved_config
