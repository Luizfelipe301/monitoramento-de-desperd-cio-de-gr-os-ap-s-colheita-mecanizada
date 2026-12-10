from __future__ import annotations

import json
import math
import random
import re
import shutil
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from PIL import Image, ImageDraw, UnidentifiedImageError
from torch.utils.data import Dataset

from app.services.detection_service import (
    ALLOWED_IMAGE_FORMATS,
    MAX_IMAGE_PIXELS,
)

IMAGE_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
ANNOTATION_TEMPLATE_NAME = "annotation.example.json"
MAX_INSTANCE_ID = np.iinfo(np.uint16).max
SURFACE_CATEGORIES = (
    "soil",
    "straw",
    "vegetative_residue",
    "white",
    "stone",
    "mixed",
    "other",
    "unrecorded",
)
LIGHTING_CATEGORIES = (
    "sunlight",
    "shade",
    "irregular",
    "overcast",
    "artificial",
    "mixed",
    "other",
    "unrecorded",
)
GRAIN_ARRANGEMENT_CATEGORIES = (
    "isolated",
    "touching",
    "mixed",
    "unrecorded",
)
FIELD_SCENARIO_GROUPS = (
    "intact_grains_soil",
    "broken_grains_soil",
    "grains_with_straw",
    "vegetation_without_grains",
    "soil_without_grains",
    "mixed_grains_vegetation",
    "unassigned",
)
HARD_NEGATIVE_TYPES = (
    "green_leaf",
    "dry_leaf",
    "pod",
    "stem",
    "root",
    "straw",
    "stone",
    "soil",
    "shadow",
    "other_vegetation",
    "other",
)
IMPURITY_LABEL_TYPES = {
    "impureza": "other",
    "impurity": "other",
    "folha_verde": "green_leaf",
    "green_leaf": "green_leaf",
    "folha_seca": "dry_leaf",
    "dry_leaf": "dry_leaf",
    "vagem": "pod",
    "pod": "pod",
    "talo": "stem",
    "talos": "stem",
    "stem": "stem",
    "raiz": "root",
    "root": "root",
    "palha": "straw",
    "straw": "straw",
    "pedra": "stone",
    "stone": "stone",
    "vegetacao_outro": "other_vegetation",
    "other_vegetation": "other_vegetation",
}
BACKGROUND_NEGATIVE_LABEL_TYPES = {
    "solo": "soil",
    "soil": "soil",
    "sombra": "shadow",
    "shadow": "shadow",
}
FIELD_SEMANTIC_ENCODING = "field_class_ids_v2"
FIELD_SEMANTIC_CLASSES = {
    0: "background",
    1: "broken_soybean_grain",
    2: "intact_soybean_grain",
    3: "impurity",
}
LEGACY_FIELD_SEMANTIC_ENCODING = "field_class_ids_v1"
LEGACY_FIELD_SEMANTIC_CLASSES = {
    0: "background",
    1: "soybean_grain",
    3: "impurity",
}


class FieldDatasetSplits(NamedTuple):
    train: list[dict[str, Any]]
    val: list[dict[str, Any]]
    test: list[dict[str, Any]]


def split_records_by_family(
    records: list[dict[str, Any]], seed: int = 42
) -> FieldDatasetSplits:
    if seed < 0:
        raise ValueError("seed não pode ser negativo.")
    seen_image_ids: set[str] = set()
    parents = list(range(len(records)))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(first: int, second: int) -> None:
        first_root, second_root = find(first), find(second)
        if first_root != second_root:
            parents[second_root] = first_root

    first_by_source_key: dict[tuple[str, ...], int] = {}
    for index, record in enumerate(records):
        image_id = record.get("image_id")
        family_id = record.get("source_family_id", image_id)
        if (
            not isinstance(image_id, str)
            or IMAGE_ID_PATTERN.fullmatch(image_id) is None
            or image_id in seen_image_ids
        ):
            raise ValueError("Os registros precisam ter image_id únicos e válidos.")
        if (
            not isinstance(family_id, str)
            or IMAGE_ID_PATTERN.fullmatch(family_id) is None
        ):
            raise ValueError(f"Família de origem inválida para {image_id}.")
        seen_image_ids.add(image_id)
        source_dataset = record.get("source_dataset", "local_field")
        session_id = record.get("capture_session_id")
        origin_id = record.get("source_origin_id")
        if not isinstance(source_dataset, str) or not source_dataset.strip():
            raise ValueError(f"Origem de dados inválida para {image_id}.")
        for field_name, value in (
            ("capture_session_id", session_id),
            ("source_origin_id", origin_id),
        ):
            if value is not None and (
                not isinstance(value, str)
                or IMAGE_ID_PATTERN.fullmatch(value) is None
            ):
                raise ValueError(f"{field_name} inválido para {image_id}.")
        source_keys = [("family", family_id)]
        if session_id is not None:
            source_keys.append(("session", session_id))
        if origin_id is not None:
            source_keys.append(("origin", source_dataset, origin_id))
        for source_key in source_keys:
            previous_index = first_by_source_key.setdefault(source_key, index)
            union(index, previous_index)

    records_by_group: dict[int, list[dict[str, Any]]] = {}
    for index, record in enumerate(records):
        root = find(index)
        records_by_group.setdefault(root, []).append(record)

    group_ids = sorted(records_by_group)
    if len(group_ids) < 3:
        raise ValueError("São necessários ao menos três grupos de origem.")
    random.Random(seed).shuffle(group_ids)
    test_count = max(1, round(len(group_ids) * 0.15))
    val_count = max(1, round(len(group_ids) * 0.15))
    train_count = len(group_ids) - test_count - val_count
    if train_count < 1:
        raise ValueError("Não há famílias suficientes para separar os conjuntos.")

    group_splits = (
        group_ids[:train_count],
        group_ids[train_count : train_count + val_count],
        group_ids[train_count + val_count :],
    )
    return FieldDatasetSplits(
        *[
            sorted(
                (
                    record
                    for group_id in split
                    for record in records_by_group[group_id]
                ),
                key=lambda record: record["image_id"],
            )
            for split in group_splits
        ]
    )


def _dataset_path(dataset_root: Path, relative_path: str) -> Path:
    root = dataset_root.resolve()
    path = (root / relative_path).resolve()
    if path == root or root not in path.parents:
        raise ValueError(f"Caminho fora do dataset: {relative_path}")
    return path


def register_image(
    image_path: Path,
    dataset_root: Path,
    image_id: str,
    source_family_id: str | None = None,
    source_dataset: str = "local_field",
    source_origin_id: str | None = None,
    capture_session_id: str | None = None,
    scenario_group: str = "unassigned",
    hard_negative_types: list[str] | None = None,
    surface_category: str = "unrecorded",
    lighting_category: str = "unrecorded",
    grain_arrangement_category: str = "unrecorded",
    camera: str = "",
    distance_cm: float | None = None,
    surface_details: str = "",
    lighting_details: str = "",
    notes: str = "",
) -> Path:
    if IMAGE_ID_PATTERN.fullmatch(image_id) is None:
        raise ValueError("O ID deve usar letras, números, hífen ou sublinhado.")
    family_id = image_id if source_family_id is None else source_family_id
    if IMAGE_ID_PATTERN.fullmatch(family_id) is None:
        raise ValueError("O ID da família deve usar letras, números, hífen ou sublinhado.")
    if not isinstance(source_dataset, str) or not source_dataset.strip():
        raise ValueError("A origem do dataset não pode ser vazia.")
    for field_name, value in (
        ("ID da origem", source_origin_id),
        ("ID da sessão", capture_session_id),
    ):
        if value is not None and (
            not isinstance(value, str) or IMAGE_ID_PATTERN.fullmatch(value) is None
        ):
            raise ValueError(f"{field_name} inválido.")
    if scenario_group not in FIELD_SCENARIO_GROUPS:
        raise ValueError(f"Grupo de cenário inválido: {scenario_group}")
    if hard_negative_types is None:
        hard_negative_types = []
    if (
        not isinstance(hard_negative_types, list)
        or any(
            not isinstance(item, str) or item not in HARD_NEGATIVE_TYPES
            for item in hard_negative_types
        )
        or len(set(hard_negative_types)) != len(hard_negative_types)
    ):
        raise ValueError("Os tipos de negativo difícil são inválidos ou repetidos.")
    if surface_category not in SURFACE_CATEGORIES:
        raise ValueError(f"Condição de superfície inválida: {surface_category}")
    if lighting_category not in LIGHTING_CATEGORIES:
        raise ValueError(f"Condição de iluminação inválida: {lighting_category}")
    if grain_arrangement_category not in GRAIN_ARRANGEMENT_CATEGORIES:
        raise ValueError(
            f"Arranjo dos grãos inválido: {grain_arrangement_category}"
        )
    if distance_cm is not None and (
        isinstance(distance_cm, bool)
        or not isinstance(distance_cm, (int, float))
        or not math.isfinite(distance_cm)
        or distance_cm <= 0
    ):
        raise ValueError("A distância de captura deve ser positiva e finita.")
    if any(
        not isinstance(value, str)
        for value in (camera, surface_details, lighting_details, notes)
    ):
        raise ValueError("Os detalhes de captura devem ser textos.")

    image_path = image_path.resolve()
    try:
        with Image.open(image_path) as image:
            if image.format not in ALLOWED_IMAGE_FORMATS:
                raise ValueError("Use uma imagem JPEG, PNG ou WEBP.")
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise ValueError("A imagem excede o limite de 20 megapixels.")
            width, height = image.size
            image.verify()
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as error:
        raise ValueError(f"Imagem inválida: {image_path}") from error

    root = dataset_root.resolve()
    image_directory = root / "images"
    annotation_directory = root / "annotations"
    image_directory.mkdir(parents=True, exist_ok=True)
    annotation_directory.mkdir(parents=True, exist_ok=True)
    destination = image_directory / f"{image_id}{image_path.suffix.lower()}"
    annotation_path = annotation_directory / f"{image_id}.json"
    if destination.exists() or annotation_path.exists():
        raise FileExistsError(f"O ID {image_id} já está registrado.")

    shutil.copy2(image_path, destination)
    record = {
        "schema_version": 4,
        "image_id": image_id,
        "source_family_id": family_id,
        "source_dataset": source_dataset.strip(),
        "source_origin_id": source_origin_id,
        "capture_session_id": capture_session_id,
        "scenario_group": scenario_group,
        "hard_negative_types": hard_negative_types,
        "image_file": destination.relative_to(root).as_posix(),
        "image_width": width,
        "image_height": height,
        "capture_conditions": {
            "surface_category": surface_category,
            "lighting_category": lighting_category,
            "grain_arrangement_category": grain_arrangement_category,
            "surface": surface_details,
            "lighting": lighting_details,
            "camera": camera,
            "distance_cm": distance_cm,
            "notes": notes,
        },
        "manual_grain_count": None,
        "counting_protocol": "",
        "annotation_status": "pending",
        "semantic_mask_file": None,
        "semantic_mask_encoding": None,
        "instance_mask_file": None,
        "impurity_regions": [],
        "background_regions": [],
        "instances": [],
    }
    annotation_path.write_text(
        json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return annotation_path


def import_labelme_annotation(
    dataset_root: Path,
    image_id: str,
    labelme_path: Path,
    intact_label: str = "grao_intacto",
    broken_label: str = "grao_quebrado",
) -> Path:
    if IMAGE_ID_PATTERN.fullmatch(image_id) is None:
        raise ValueError("ID de imagem inválido.")
    root = dataset_root.resolve()
    annotation_path = root / "annotations" / f"{image_id}.json"
    if not annotation_path.is_file():
        raise FileNotFoundError(f"Registro não encontrado: {annotation_path}")
    record = json.loads(annotation_path.read_text(encoding="utf-8"))
    image_path = _dataset_path(root, record["image_file"])
    with Image.open(image_path) as image:
        if (image.width, image.height) != (
            record["image_width"],
            record["image_height"],
        ):
            raise ValueError("A resolução da imagem registrada foi alterada.")
    labelme = json.loads(labelme_path.read_text(encoding="utf-8"))
    labelme_image_path = labelme.get("imagePath")
    if labelme_image_path is not None and (
        not isinstance(labelme_image_path, str)
        or Path(labelme_image_path).name != Path(record["image_file"]).name
    ):
        raise ValueError("O arquivo LabelMe aponta para outra fotografia.")
    if (labelme.get("imageWidth"), labelme.get("imageHeight")) != (
        record["image_width"],
        record["image_height"],
    ):
        raise ValueError("A resolução da anotação LabelMe não corresponde à imagem.")

    shapes = labelme.get("shapes", [])
    if not isinstance(shapes, list):
        raise ValueError("O campo shapes do LabelMe precisa ser uma lista.")
    if (
        not isinstance(intact_label, str)
        or not isinstance(broken_label, str)
        or not intact_label.strip()
        or not broken_label.strip()
    ):
        raise ValueError("Os rótulos de grãos não podem ser vazios.")
    if intact_label == broken_label:
        raise ValueError("Grão intacto e quebrado precisam de rótulos distintos.")
    non_grain_labels = {
        *IMPURITY_LABEL_TYPES,
        "impureza",
        "impurity",
        "fundo",
        "background",
        "grao_de_soja",
        "grao_soja",
        "grao_ambiguo",
    }
    if (
        intact_label in {"grao_quebrado", "broken_grain", *non_grain_labels}
        or broken_label in {"grao_intacto", "intact_grain", *non_grain_labels}
    ):
        raise ValueError("Um rótulo personalizado conflita com a classe oposta.")
    grain_class_by_label = {
        "grao_intacto": 2,
        "intact_grain": 2,
        intact_label: 2,
        "grao_quebrado": 1,
        "broken_grain": 1,
        broken_label: 1,
    }
    impurity_regions: list[dict[str, Any]] = []
    background_regions: list[dict[str, Any]] = []
    annotated_regions: list[dict[str, Any]] = []
    instances: list[dict[str, Any]] = []
    for shape in shapes:
        if not isinstance(shape, dict):
            raise ValueError("Cada shape do LabelMe precisa ser um objeto JSON.")
        shape_label = shape.get("label")
        if not isinstance(shape_label, str):
            raise ValueError("Cada shape do LabelMe precisa de um rótulo textual.")
        if shape_label in grain_class_by_label:
            class_id = grain_class_by_label[shape_label]
            instance_id = len(instances) + 1
            if instance_id > MAX_INSTANCE_ID:
                raise ValueError("O formato PNG 16-bit suporta no máximo 65.535 IDs.")
            instance = {
                "instance_id": instance_id,
                "class": (
                    "grao_intacto" if class_id == 2 else "grao_quebrado"
                ),
                "polygon": shape.get("points", []),
                "flags": shape.get("flags", {}),
            }
            instances.append(instance)
            polygon = instance["polygon"]
        elif shape_label in ("fundo", "background"):
            continue
        elif shape_label in ("grao_de_soja", "grao_soja", "grao_ambiguo"):
            raise ValueError(
                f"O rótulo {shape_label!r} não distingue grão intacto de quebrado; "
                "use grao_intacto ou grao_quebrado."
            )
        else:
            if shape_label in BACKGROUND_NEGATIVE_LABEL_TYPES:
                background_regions.append(
                    {
                        "material_type": BACKGROUND_NEGATIVE_LABEL_TYPES[shape_label],
                        "polygon": shape.get("points", []),
                    }
                )
                class_id = None
                instance_id = None
                polygon = shape.get("points", [])
            elif shape_label in IMPURITY_LABEL_TYPES:
                class_id = 3
                instance_id = None
                polygon = shape.get("points", [])
                impurity_regions.append(
                    {
                        "material_type": IMPURITY_LABEL_TYPES[shape_label],
                        "polygon": polygon,
                    }
                )
            else:
                raise ValueError(f"Rótulo LabelMe não reconhecido: {shape_label!r}")
        flags = shape.get("flags", {})
        if not isinstance(flags, dict) or any(
            not isinstance(key, str) or not isinstance(value, bool)
            for key, value in flags.items()
        ):
            raise ValueError("As flags LabelMe devem ser um objeto de valores booleanos.")
        if shape.get("shape_type", "polygon") != "polygon":
            raise ValueError("As anotações de campo precisam ser polígonos.")
        if not isinstance(polygon, list) or len(polygon) < 3:
            raise ValueError("Cada polígono precisa ter pelo menos 3 pontos.")
        if class_id is not None:
            annotated_regions.append(
                {
                    "class_id": class_id,
                    "instance_id": instance_id,
                    "polygon": polygon,
                }
            )

    width, height = record["image_width"], record["image_height"]
    semantic_pixels = np.zeros((height, width), dtype=np.uint8)
    instance_pixels = np.zeros((height, width), dtype=np.uint16)
    for annotated_region in annotated_regions:
        polygon = annotated_region["polygon"]
        if any(
            not isinstance(point, list)
            or len(point) != 2
            or not 0 <= float(point[0]) < width
            or not 0 <= float(point[1]) < height
            for point in polygon
        ):
            raise ValueError("Há pontos de anotação fora da imagem.")
        rounded_points = [
            (
                min(width - 1, max(0, round(float(x)))),
                min(height - 1, max(0, round(float(y)))),
            )
            for x, y in polygon
        ]
        twice_area = abs(
            sum(
                x1 * y2 - x2 * y1
                for (x1, y1), (x2, y2) in zip(
                    rounded_points, rounded_points[1:] + rounded_points[:1]
                )
            )
        )
        if twice_area == 0:
            raise ValueError("Cada anotação precisa delimitar uma área.")
        left = min(point[0] for point in rounded_points)
        top = min(point[1] for point in rounded_points)
        right = max(point[0] for point in rounded_points) + 1
        bottom = max(point[1] for point in rounded_points) + 1
        polygon_pixels = Image.new("1", (right - left, bottom - top), 0)
        ImageDraw.Draw(polygon_pixels).polygon(
            [(x - left, y - top) for x, y in rounded_points], fill=1
        )
        polygon_array = np.asarray(polygon_pixels, dtype=bool)
        semantic_region = semantic_pixels[top:bottom, left:right]
        overlap_area = int(np.count_nonzero(polygon_array & (semantic_region > 0)))
        perimeter = sum(
            np.hypot(x2 - x1, y2 - y1)
            for (x1, y1), (x2, y2) in zip(
                rounded_points, rounded_points[1:] + rounded_points[:1]
            )
        )
        if overlap_area > max(2, int(np.ceil(perimeter))):
            raise ValueError("Há polígonos de classes diferentes ou grãos sobrepostos.")
        new_pixels = polygon_array & (semantic_region == 0)
        if not np.any(new_pixels):
            raise ValueError("Uma anotação não cobre pixels novos.")
        semantic_region[new_pixels] = annotated_region["class_id"]
        instance_id = annotated_region["instance_id"]
        if instance_id is not None:
            instance_region = instance_pixels[top:bottom, left:right]
            instance_region[new_pixels] = instance_id

    for region in background_regions:
        polygon = region["polygon"]
        if any(
            not isinstance(point, list)
            or len(point) != 2
            or not 0 <= float(point[0]) < width
            or not 0 <= float(point[1]) < height
            for point in polygon
        ):
            raise ValueError("Há pontos de anotação fora da imagem.")
        rounded_points = [
            (
                min(width - 1, max(0, round(float(x)))),
                min(height - 1, max(0, round(float(y)))),
            )
            for x, y in polygon
        ]
        if len(rounded_points) < 3:
            raise ValueError("Cada polígono precisa ter pelo menos 3 pontos.")
        left = min(point[0] for point in rounded_points)
        top = min(point[1] for point in rounded_points)
        right = max(point[0] for point in rounded_points) + 1
        bottom = max(point[1] for point in rounded_points) + 1
        region_pixels = Image.new("1", (right - left, bottom - top), 0)
        ImageDraw.Draw(region_pixels).polygon(
            [(x - left, y - top) for x, y in rounded_points], fill=1
        )
        region_array = np.asarray(region_pixels, dtype=bool)
        semantic_region = semantic_pixels[top:bottom, left:right]
        if np.any(region_array & (semantic_region > 0)):
            raise ValueError(
                "Uma região de solo/sombra se sobrepõe a um grão ou impureza."
            )

    semantic_path = root / "semantic_masks" / f"{image_id}.png"
    instance_path = root / "instance_masks" / f"{image_id}.png"
    semantic_path.parent.mkdir(parents=True, exist_ok=True)
    instance_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(semantic_pixels).save(semantic_path)
    Image.fromarray(instance_pixels).save(instance_path)

    record.update(
        {
            "manual_grain_count": len(instances),
            "annotation_status": "semantic_and_instances_complete",
            "semantic_mask_file": semantic_path.relative_to(root).as_posix(),
            "semantic_mask_encoding": FIELD_SEMANTIC_ENCODING,
            "semantic_classes": {
                str(class_id): class_name
                for class_id, class_name in FIELD_SEMANTIC_CLASSES.items()
            },
            "impurity_regions": impurity_regions,
            "background_regions": background_regions,
            "hard_negative_types": sorted(
                set(record.get("hard_negative_types", []))
                | {
                    region["material_type"]
                    for region in impurity_regions + background_regions
                }
            ),
            "instance_mask_file": instance_path.relative_to(root).as_posix(),
            "instances": instances,
        }
    )
    annotation_path.write_text(
        json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return annotation_path


def load_record(dataset_root: Path, image_id: str) -> dict[str, Any]:
    if IMAGE_ID_PATTERN.fullmatch(image_id) is None:
        raise ValueError("ID de imagem inválido.")
    path = dataset_root.resolve() / "annotations" / f"{image_id}.json"
    if not path.is_file():
        raise FileNotFoundError(f"Registro não encontrado: {path}")
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("image_id") != image_id:
        raise ValueError(f"O ID dentro do registro não corresponde a {path.name}.")
    _dataset_path(dataset_root, record["image_file"])
    return record


def load_reference_masks(
    dataset_root: Path, record: dict[str, Any]
) -> tuple[np.ndarray | None, np.ndarray | None]:
    root = dataset_root.resolve()
    semantic_labels = load_semantic_labels(dataset_root, record)
    semantic = (
        np.isin(semantic_labels, (1, 2)) if semantic_labels is not None else None
    )
    instances = _load_mask(root, record.get("instance_mask_file"), preserve_ids=True)
    expected_size = (record["image_width"], record["image_height"])
    for name, mask in (("semântica", semantic), ("instâncias", instances)):
        if mask is not None and (mask.shape[1], mask.shape[0]) != expected_size:
            raise ValueError(f"A máscara {name} tem resolução diferente da imagem.")
    return semantic, instances


class FieldSoybeanSegmentationDataset(Dataset[tuple[Any, Any]]):
    def __init__(
        self,
        dataset_root: Path,
        records: list[dict[str, Any]],
        image_size: int = 320,
    ) -> None:
        if image_size < 32:
            raise ValueError("image_size deve ser pelo menos 32.")
        if not records or any(not record.get("semantic_mask_file") for record in records):
            raise ValueError("O treinamento exige registros com máscaras semânticas.")
        if any(
            record.get("semantic_mask_encoding") != FIELD_SEMANTIC_ENCODING
            for record in records
        ):
            raise ValueError(
                "O treino de campo exige rótulos v2 separados em intacto/quebrado; "
                "reimporte ou revise as anotações antigas."
            )
        self.dataset_root = dataset_root.resolve()
        self.records = records
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[Any, Any]:
        import torch

        record = self.records[index]
        image_path = _dataset_path(self.dataset_root, record["image_file"])
        with Image.open(image_path) as source_image:
            image = source_image.convert("RGB").resize(
                (self.image_size, round(self.image_size * 0.8)),
                Image.Resampling.BILINEAR,
            )
        semantic_labels = load_semantic_labels(self.dataset_root, record)
        if semantic_labels is None:
            raise ValueError(f"Máscara semântica ausente: {record['image_id']}")
        label_image = Image.fromarray(semantic_labels, mode="L").resize(
            (self.image_size, round(self.image_size * 0.8)),
            Image.Resampling.NEAREST,
        )
        image_array = np.asarray(image, dtype=np.float32) / 255
        image_array = np.transpose(image_array, (2, 0, 1)).copy()
        label_array = np.asarray(label_image, dtype=np.int64).copy()
        return torch.from_numpy(image_array), torch.from_numpy(label_array)


def load_semantic_labels(
    dataset_root: Path, record: dict[str, Any]
) -> np.ndarray | None:
    root = dataset_root.resolve()
    pixels = _load_mask(root, record.get("semantic_mask_file"))
    if pixels is None:
        return None
    encoding = record.get("semantic_mask_encoding")
    if encoding == FIELD_SEMANTIC_ENCODING:
        if not set(np.unique(pixels)).issubset(FIELD_SEMANTIC_CLASSES):
            raise ValueError("A máscara semântica contém IDs de classe desconhecidos.")
        return pixels.astype(np.uint8, copy=False)
    if encoding == LEGACY_FIELD_SEMANTIC_ENCODING:
        if not set(np.unique(pixels)).issubset(LEGACY_FIELD_SEMANTIC_CLASSES):
            raise ValueError("A máscara legada contém IDs de classe desconhecidos.")
        return pixels.astype(np.uint8, copy=False)
    if encoding not in (None, "binary_v0"):
        raise ValueError(f"Codificação de máscara não suportada: {encoding}")
    return (pixels > 0).astype(np.uint8)


def _load_mask(
    root: Path, relative_path: str | None, preserve_ids: bool = False
) -> np.ndarray | None:
    if relative_path is None:
        return None
    path = _dataset_path(root, relative_path)
    if not path.is_file():
        raise FileNotFoundError(f"Máscara não encontrada: {path}")
    with Image.open(path) as image:
        pixels = np.asarray(image).copy()
    if pixels.ndim != 2:
        raise ValueError(f"A máscara deve ser monocromática: {path}")
    if preserve_ids and (
        np.any(pixels < 0) or (pixels.size and int(pixels.max()) > MAX_INSTANCE_ID)
    ):
        raise ValueError(f"IDs fora do intervalo PNG 16-bit: {path}")
    return pixels


def validate_dataset(dataset_root: Path) -> list[str]:
    root = dataset_root.resolve()
    annotation_directory = root / "annotations"
    if not annotation_directory.is_dir():
        raise ValueError(f"Pasta de anotações não encontrada: {annotation_directory}")
    reports: list[str] = []
    for annotation_path in sorted(annotation_directory.glob("*.json")):
        if annotation_path.name == ANNOTATION_TEMPLATE_NAME:
            continue
        record = json.loads(annotation_path.read_text(encoding="utf-8"))
        image_id = record.get("image_id")
        if (
            not isinstance(image_id, str)
            or IMAGE_ID_PATTERN.fullmatch(image_id) is None
            or image_id != annotation_path.stem
        ):
            raise ValueError(f"ID de imagem inválido em {annotation_path.name}.")
        image_width, image_height = (
            record.get("image_width"),
            record.get("image_height"),
        )
        if (
            not isinstance(image_width, int)
            or isinstance(image_width, bool)
            or image_width < 1
            or not isinstance(image_height, int)
            or isinstance(image_height, bool)
            or image_height < 1
        ):
            raise ValueError(f"Resolução inválida em {annotation_path.name}.")
        family_id = record.get("source_family_id", image_id)
        if (
            not isinstance(family_id, str)
            or IMAGE_ID_PATTERN.fullmatch(family_id) is None
        ):
            raise ValueError(f"Família de origem inválida em {annotation_path.name}.")
        source_dataset = record.get("source_dataset", "local_field")
        if not isinstance(source_dataset, str) or not source_dataset.strip():
            raise ValueError(f"Origem de dados inválida em {annotation_path.name}.")
        for field_name in ("source_origin_id", "capture_session_id"):
            value = record.get(field_name)
            if value is not None and (
                not isinstance(value, str) or IMAGE_ID_PATTERN.fullmatch(value) is None
            ):
                raise ValueError(
                    f"{field_name} inválido em {annotation_path.name}."
                )
        if record.get("scenario_group", "unassigned") not in FIELD_SCENARIO_GROUPS:
            raise ValueError(f"Grupo de cenário inválido em {annotation_path.name}.")
        negative_types = record.get("hard_negative_types", [])
        if (
            not isinstance(negative_types, list)
            or any(
                not isinstance(item, str) or item not in HARD_NEGATIVE_TYPES
                for item in negative_types
            )
            or len(set(negative_types)) != len(negative_types)
        ):
            raise ValueError(
                f"Tipos de negativo difícil inválidos em {annotation_path.name}."
            )
        impurity_regions = record.get("impurity_regions", [])
        if not isinstance(impurity_regions, list) or any(
            not isinstance(region, dict)
            or region.get("material_type") not in HARD_NEGATIVE_TYPES
            or not isinstance(region.get("polygon"), list)
            or len(region["polygon"]) < 3
            for region in impurity_regions
        ):
            raise ValueError(
                f"Regiões de impureza inválidas em {annotation_path.name}."
            )
        background_regions = record.get("background_regions", [])
        if not isinstance(background_regions, list) or any(
            not isinstance(region, dict)
            or region.get("material_type") not in {"soil", "shadow"}
            or not isinstance(region.get("polygon"), list)
            or len(region["polygon"]) < 3
            for region in background_regions
        ):
            raise ValueError(
                f"Regiões de fundo inválidas em {annotation_path.name}."
            )
        for region in impurity_regions + background_regions:
            if any(
                not isinstance(point, list)
                or len(point) != 2
                or any(
                    isinstance(coordinate, bool)
                    or not isinstance(coordinate, (int, float))
                    or not math.isfinite(coordinate)
                    for coordinate in point
                )
                or not 0 <= point[0] < image_width
                or not 0 <= point[1] < image_height
                for point in region["polygon"]
            ):
                raise ValueError(
                    f"Coordenadas de regiões inválidas em {annotation_path.name}."
                )
        conditions = record.get("capture_conditions", {})
        if not isinstance(conditions, dict):
            raise ValueError(f"Condições de captura inválidas em {annotation_path.name}.")
        if conditions.get("surface_category", "unrecorded") not in SURFACE_CATEGORIES:
            raise ValueError(f"Superfície inválida em {annotation_path.name}.")
        if conditions.get("lighting_category", "unrecorded") not in LIGHTING_CATEGORIES:
            raise ValueError(f"Iluminação inválida em {annotation_path.name}.")
        if (
            conditions.get("grain_arrangement_category", "unrecorded")
            not in GRAIN_ARRANGEMENT_CATEGORIES
        ):
            raise ValueError(f"Arranjo dos grãos inválido em {annotation_path.name}.")
        distance_cm = conditions.get("distance_cm")
        if distance_cm is not None and (
            isinstance(distance_cm, bool)
            or not isinstance(distance_cm, (int, float))
            or not math.isfinite(distance_cm)
            or distance_cm <= 0
        ):
            raise ValueError(f"Distância de captura inválida em {annotation_path.name}.")
        if any(
            not isinstance(conditions.get(key, ""), str)
            for key in ("camera", "surface", "lighting", "notes")
        ):
            raise ValueError(f"Detalhes de captura inválidos em {annotation_path.name}.")
        image_path = _dataset_path(root, record["image_file"])
        if not image_path.is_file():
            raise FileNotFoundError(f"Imagem não encontrada: {image_path}")
        with Image.open(image_path) as image:
            if (image.width, image.height) != (
                record.get("image_width"),
                record.get("image_height"),
            ):
                raise ValueError(f"Resolução incorreta em {annotation_path.name}.")
            image.verify()

        semantic_labels = load_semantic_labels(root, record)
        semantic, instance_mask = load_reference_masks(root, record)
        count = record.get("manual_grain_count")
        if count is not None and (
            not isinstance(count, int) or isinstance(count, bool) or count < 0
        ):
            raise ValueError(f"Contagem manual inválida em {annotation_path.name}.")
        if instance_mask is not None:
            ids = np.unique(instance_mask)
            ids = ids[ids != 0]
            available_ids = {int(value) for value in ids}
            if count is not None and len(ids) != count:
                raise ValueError(
                    f"Máscara individual tem {len(ids)} IDs, mas a contagem manual é {count}."
                )
            instances = record.get("instances", [])
            if not isinstance(instances, list) or len(instances) != len(ids):
                raise ValueError(
                    f"Metadados de instância e IDs divergem em {annotation_path.name}."
                )
            instance_ids: set[int] = set()
            for instance in instances:
                if not isinstance(instance, dict):
                    raise ValueError(
                        f"Instância inválida em {annotation_path.name}."
                    )
                instance_id = instance.get("instance_id")
                if (
                    not isinstance(instance_id, int)
                    or isinstance(instance_id, bool)
                    or instance_id < 1
                    or instance_id in instance_ids
                    or instance_id not in available_ids
                ):
                    raise ValueError(
                        f"ID de instância inválido em {annotation_path.name}."
                    )
                instance_ids.add(instance_id)
                flags = instance.get("flags", {})
                if not isinstance(flags, dict) or any(
                    not isinstance(key, str) or not isinstance(value, bool)
                    for key, value in flags.items()
                ):
                    raise ValueError(
                        f"Flags de instância inválidas em {annotation_path.name}."
                    )
                instance_class = instance.get("class")
                if record.get("semantic_mask_encoding") == FIELD_SEMANTIC_ENCODING:
                    expected_class_id = {
                        "grao_quebrado": 1,
                        "grao_intacto": 2,
                    }.get(instance_class)
                else:
                    expected_class_id = {
                        "grao_soja": 1,
                        "grao_de_soja": 1,
                    }.get(instance_class)
                if expected_class_id is None:
                    raise ValueError(
                        f"Classe de instância inválida em {annotation_path.name}."
                    )
                if semantic_labels is not None:
                    selected_labels = np.unique(
                        semantic_labels[instance_mask == instance_id]
                    )
                    expected_labels = (
                        {expected_class_id}
                        if record.get("semantic_mask_encoding")
                        == FIELD_SEMANTIC_ENCODING
                        else {1}
                    )
                    if set(selected_labels) != expected_labels:
                        raise ValueError(
                            f"Classe semântica e classe da instância divergem "
                            f"em {annotation_path.name}."
                        )
            if semantic is not None and not np.array_equal(
                semantic, instance_mask > 0
            ):
                raise ValueError(
                    f"A máscara semântica e a máscara individual divergem em {annotation_path.name}."
                )
        reports.append(
            f"{image_id} (família {family_id}): "
            f"{record['image_width']}x{record['image_height']}, "
            f"count={count if count is not None else 'pendente'}, "
            f"instancias={'sim' if instance_mask is not None else 'nao'}, "
            f"mascara={'sim' if semantic is not None else 'nao'}"
        )
    return reports


def validate_v2_metadata(
    dataset_root: Path, records: list[dict[str, Any]]
) -> None:
    if not records:
        raise ValueError("O dataset v2 de campo não contém registros.")
    if any(record.get("schema_version") != 4 for record in records):
        raise ValueError(
            "O dataset v2 deve usar exclusivamente registros de schema_version 4."
        )

    vegetation_types = {
        "green_leaf",
        "dry_leaf",
        "pod",
        "stem",
        "root",
        "straw",
        "other_vegetation",
    }
    expected_negative_types = {
        "intact_grains_soil": {"soil"},
        "broken_grains_soil": {"soil"},
        "grains_with_straw": {"straw"},
        "vegetation_without_grains": vegetation_types,
        "soil_without_grains": {"soil", "stone", "shadow"},
        "mixed_grains_vegetation": vegetation_types,
    }
    for record in records:
        image_id = record["image_id"]
        if (
            not record.get("capture_session_id")
            or not record.get("source_origin_id")
            or record.get("scenario_group") not in expected_negative_types
        ):
            raise ValueError(
                f"{image_id}: informe sessão, origem e um dos seis grupos de cenário."
            )
        if not record.get("semantic_mask_file") or not record.get("instance_mask_file"):
            raise ValueError(f"{image_id}: faltam máscaras semântica ou individual.")
        if (
            record.get("semantic_mask_encoding") != FIELD_SEMANTIC_ENCODING
            or record.get("annotation_status") != "semantic_and_instances_complete"
        ):
            raise ValueError(
                f"{image_id}: exige anotação v2 semântica e por instância completa."
            )
        negative_regions = record.get("impurity_regions", []) + record.get(
            "background_regions", []
        )
        annotated_materials = {
            region["material_type"] for region in negative_regions
        }
        negative_types = set(record.get("hard_negative_types", []))
        if not negative_types or not negative_types.issubset(annotated_materials):
            raise ValueError(
                f"{image_id}: cada tipo de negativo deve ter uma região anotada."
            )
        scenario_group = record["scenario_group"]
        if not negative_types.intersection(expected_negative_types[scenario_group]):
            raise ValueError(
                f"{image_id}: os materiais anotados não correspondem ao cenário "
                f"{scenario_group}."
            )
        semantic_labels = load_semantic_labels(dataset_root, record)
        if semantic_labels is None:
            raise ValueError(f"{image_id}: máscara semântica não encontrada.")
        grain_classes = set(np.unique(semantic_labels)) & {1, 2}
        if scenario_group in {
            "vegetation_without_grains",
            "soil_without_grains",
        }:
            if grain_classes:
                raise ValueError(
                    f"{image_id}: cenário sem grãos contém pixels anotados como grão."
                )
        elif not grain_classes:
            raise ValueError(
                f"{image_id}: cenário com grãos não contém pixels de grão anotados."
            )
        if scenario_group == "intact_grains_soil" and 2 not in grain_classes:
            raise ValueError(f"{image_id}: não há grão intacto anotado.")
        if scenario_group == "broken_grains_soil" and 1 not in grain_classes:
            raise ValueError(f"{image_id}: não há grão quebrado anotado.")
