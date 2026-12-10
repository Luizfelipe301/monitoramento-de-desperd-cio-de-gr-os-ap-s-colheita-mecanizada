from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from app.experiments.field_validation.dataset import (
    ANNOTATION_TEMPLATE_NAME,
    FIELD_SCENARIO_GROUPS,
    FIELD_SEMANTIC_CLASSES,
    FIELD_SEMANTIC_ENCODING,
    FieldDatasetSplits,
    IMAGE_ID_PATTERN,
    split_records_by_family,
    validate_dataset,
    validate_v2_metadata,
)
from app.services.detection_service import ALLOWED_IMAGE_FORMATS, MAX_IMAGE_PIXELS

MIN_IMAGE_SHORT_SIDE = 768
MIN_IMAGE_LONG_SIDE = 1024
PERCEPTUAL_HASH_MAX_DISTANCE = 4
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as image_file:
        for block in iter(lambda: image_file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _perceptual_hash(path: Path) -> int:
    with Image.open(path) as source:
        grayscale = source.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
    coefficients = cv2.dct(np.asarray(grayscale, dtype=np.float32))[:8, :8]
    median = float(np.median(coefficients.reshape(-1)[1:]))
    bits = coefficients > median
    result = 0
    for index, value in enumerate(bits.reshape(-1)):
        if value:
            result |= 1 << index
    return result


def _hamming_distance(first: int, second: int) -> int:
    return bin(first ^ second).count("1")


def _resolve_dataset_file(
    root: Path, relative_path: Any, description: str, errors: list[str]
) -> Path | None:
    if not isinstance(relative_path, str) or not relative_path.strip():
        errors.append(f"{description}: caminho ausente ou inválido.")
        return None
    path = (root / relative_path).resolve()
    if path == root or root not in path.parents:
        errors.append(f"{description}: caminho fora do dataset ({relative_path}).")
        return None
    if not path.is_file():
        errors.append(f"{description}: arquivo não encontrado ({relative_path}).")
        return None
    return path


def _read_records(root: Path, errors: list[str]) -> list[dict[str, Any]]:
    annotation_directory = root / "annotations"
    records: list[dict[str, Any]] = []
    for path in sorted(annotation_directory.glob("*.json")):
        if path.name == ANNOTATION_TEMPLATE_NAME:
            continue
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            errors.append(f"Anotação ilegível {path.name}: {error}")
            continue
        if not isinstance(record, dict):
            errors.append(f"A anotação {path.name} precisa conter um objeto JSON.")
            continue
        records.append(record)
    return records


def _record_group_ids(
    records: list[dict[str, Any]],
    duplicate_pairs: list[tuple[str, str]],
) -> dict[str, str]:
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

    first_by_key: dict[tuple[str, ...], int] = {}
    index_by_id: dict[str, int] = {}
    for index, record in enumerate(records):
        image_id = record["image_id"]
        index_by_id[image_id] = index
        keys = [
            ("family", record["source_family_id"]),
            ("session", record["capture_session_id"]),
            ("origin", record["source_dataset"], record["source_origin_id"]),
        ]
        for key in keys:
            previous = first_by_key.setdefault(key, index)
            union(index, previous)

    for first_id, second_id in duplicate_pairs:
        union(index_by_id[first_id], index_by_id[second_id])

    members_by_root: dict[int, list[str]] = {}
    for index, record in enumerate(records):
        members_by_root.setdefault(find(index), []).append(record["image_id"])
    root_to_group = {
        root_index: f"leak_group_{group_number:04d}"
        for group_number, root_index in enumerate(
            sorted(members_by_root, key=lambda item: min(members_by_root[item])), 1
        )
    }
    return {
        record["image_id"]: root_to_group[find(index)]
        for index, record in enumerate(records)
    }


def _split_with_duplicate_groups(
    records: list[dict[str, Any]],
    duplicate_pairs: list[tuple[str, str]],
    seed: int,
) -> tuple[FieldDatasetSplits, dict[str, str]]:
    group_by_image = _record_group_ids(records, duplicate_pairs)
    grouped_records: list[dict[str, Any]] = []
    for record in records:
        group_id = group_by_image[record["image_id"]]
        grouped_record = dict(record)
        grouped_record["source_family_id"] = group_id
        grouped_record["capture_session_id"] = None
        grouped_record["source_origin_id"] = None
        grouped_records.append(grouped_record)

    return split_records_by_family(grouped_records, seed=seed), group_by_image


def validate_field_training_intake(
    dataset_root: Path, *, write_splits: bool = False, seed: int = 42
) -> dict[str, Any]:
    root = dataset_root.resolve()
    errors: list[str] = []
    warnings: list[str] = []
    required_directories = (
        "images",
        "annotations",
        "semantic_masks",
        "instance_masks",
        "results",
    )
    for directory_name in required_directories:
        if not (root / directory_name).is_dir():
            errors.append(f"Pasta obrigatória ausente: {directory_name}/")

    image_directory = root / "images"
    image_paths = (
        sorted(
            path
            for path in image_directory.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        if image_directory.is_dir()
        else []
    )
    image_paths_by_id: dict[str, list[Path]] = {}
    for path in image_paths:
        image_paths_by_id.setdefault(path.stem, []).append(path)
    if image_directory.is_dir():
        for path in image_directory.iterdir():
            if (
                path.is_file()
                and path.name != ".gitkeep"
                and path.suffix.lower() not in IMAGE_SUFFIXES
            ):
                errors.append(f"Formato de arquivo não aceito em images/: {path.name}.")
    for image_id, paths in image_paths_by_id.items():
        if len(paths) > 1:
            errors.append(
                f"ID de imagem duplicado em images/: {image_id} "
                f"({', '.join(path.name for path in paths)})."
            )

    records = _read_records(root, errors) if (root / "annotations").is_dir() else []
    records_by_id: dict[str, dict[str, Any]] = {}
    for record in records:
        image_id = record.get("image_id")
        if not isinstance(image_id, str) or IMAGE_ID_PATTERN.fullmatch(image_id) is None:
            errors.append("Há uma anotação sem image_id válido.")
            continue
        if image_id in records_by_id:
            errors.append(f"Há mais de uma anotação para {image_id}.")
            continue
        records_by_id[image_id] = record

    image_ids = set(image_paths_by_id)
    record_ids = set(records_by_id)
    for image_id in sorted(image_ids - record_ids):
        errors.append(f"Imagem sem anotação e máscaras: {image_id}.")
    for image_id in sorted(record_ids - image_ids):
        errors.append(f"Anotação sem imagem: {image_id}.")

    duplicate_pairs: list[tuple[str, str]] = []
    duplicate_candidates: list[dict[str, Any]] = []
    hashes: dict[str, tuple[str, int]] = {}
    for image_id, paths in sorted(image_paths_by_id.items()):
        if len(paths) != 1:
            continue
        path = paths[0]
        try:
            with Image.open(path) as image:
                width, height = image.size
                image_format = image.format
                image.verify()
            if image_format not in ALLOWED_IMAGE_FORMATS:
                errors.append(f"Formato de imagem não suportado: {path.name}.")
            if min(width, height) < MIN_IMAGE_SHORT_SIDE or max(
                width, height
            ) < MIN_IMAGE_LONG_SIDE:
                errors.append(
                    f"{path.name}: resolução {width}x{height} abaixo do mínimo "
                    f"{MIN_IMAGE_LONG_SIDE}x{MIN_IMAGE_SHORT_SIDE}."
                )
            aspect_ratio = max(width, height) / min(width, height)
            if not 1.10 <= aspect_ratio <= 1.40:
                warnings.append(
                    f"{path.name}: proporção {aspect_ratio:.3f}; o carregador "
                    "redimensiona para 5:4 e pode distorcer a geometria."
                )
            if width * height > MAX_IMAGE_PIXELS:
                errors.append(f"{path.name}: excede o limite de 20 megapixels.")
            hashes[image_id] = (_file_sha256(path), _perceptual_hash(path))
            record = records_by_id.get(image_id)
            if record is not None and (
                record.get("image_width") != width
                or record.get("image_height") != height
            ):
                errors.append(
                    f"{path.name}: dimensões diferentes das registradas na anotação."
                )
        except (
            OSError,
            UnidentifiedImageError,
            Image.DecompressionBombError,
            cv2.error,
        ) as error:
            errors.append(f"Imagem inválida {path.name}: {error}")

    hash_ids = sorted(hashes)
    for first_index, first_id in enumerate(hash_ids):
        first_sha, first_hash = hashes[first_id]
        for second_id in hash_ids[first_index + 1 :]:
            second_sha, second_hash = hashes[second_id]
            distance = _hamming_distance(first_hash, second_hash)
            if first_sha == second_sha or distance <= PERCEPTUAL_HASH_MAX_DISTANCE:
                duplicate_pairs.append((first_id, second_id))
                duplicate_type = "exact_bytes" if first_sha == second_sha else "perceptual"
                duplicate_candidates.append(
                    {
                        "image_ids": [first_id, second_id],
                        "type": duplicate_type,
                        "phash_distance": distance,
                    }
                )
                warnings.append(
                    f"Possível duplicata {first_id}/{second_id} "
                    f"({duplicate_type}, distância pHash {distance}); "
                    "serão mantidas no mesmo grupo de divisão."
                )

    class_pixel_counts = {
        str(class_id): 0 for class_id in FIELD_SEMANTIC_CLASSES
    }
    valid_records: list[dict[str, Any]] = []
    mask_files_referenced: dict[str, set[str]] = {
        "semantic_masks": set(),
        "instance_masks": set(),
    }
    for image_id, record in sorted(records_by_id.items()):
        if record.get("schema_version") != 4:
            errors.append(f"{image_id}: schema_version precisa ser 4.")
        if record.get("semantic_mask_encoding") != FIELD_SEMANTIC_ENCODING:
            errors.append(f"{image_id}: exige máscara semântica v2.")
        if record.get("annotation_status") != "semantic_and_instances_complete":
            errors.append(f"{image_id}: anotação semântica/individual incompleta.")
        if record.get("scenario_group") not in FIELD_SCENARIO_GROUPS[:-1]:
            errors.append(f"{image_id}: grupo de cenário ausente ou unassigned.")
        if record.get("semantic_classes") != {
            str(class_id): class_name
            for class_id, class_name in FIELD_SEMANTIC_CLASSES.items()
        }:
            errors.append(f"{image_id}: mapeamento das quatro classes inválido.")
        for key in ("source_family_id", "capture_session_id", "source_origin_id"):
            value = record.get(key)
            if not isinstance(value, str) or IMAGE_ID_PATTERN.fullmatch(value) is None:
                errors.append(f"{image_id}: {key} obrigatório ou inválido.")
        source_dataset = record.get("source_dataset")
        if not isinstance(source_dataset, str) or not source_dataset.strip():
            errors.append(f"{image_id}: source_dataset obrigatório.")

        image_path = _resolve_dataset_file(
            root, record.get("image_file"), f"{image_id} imagem", errors
        )
        if image_path is not None and image_path.parent != image_directory.resolve():
            errors.append(f"{image_id}: imagem deve estar diretamente em images/.")
        elif (
            image_path is not None
            and image_id in image_paths_by_id
            and len(image_paths_by_id[image_id]) == 1
            and image_path.resolve() != image_paths_by_id[image_id][0].resolve()
        ):
            errors.append(f"{image_id}: image_file não corresponde ao arquivo de images/.")

        semantic_path = _resolve_dataset_file(
            root,
            record.get("semantic_mask_file"),
            f"{image_id} máscara semântica",
            errors,
        )
        instance_path = _resolve_dataset_file(
            root,
            record.get("instance_mask_file"),
            f"{image_id} máscara de instâncias",
            errors,
        )
        if semantic_path is not None:
            mask_files_referenced["semantic_masks"].add(semantic_path.name)
            if semantic_path.name != f"{image_id}.png":
                errors.append(f"{image_id}: máscara semântica deve ser {image_id}.png.")
            try:
                with Image.open(semantic_path) as mask_image:
                    if mask_image.format != "PNG" or mask_image.mode != "L":
                        errors.append(
                            f"{image_id}: máscara semântica precisa ser PNG "
                            "monocromático de 8 bits (modo L)."
                        )
                    semantic = np.asarray(mask_image).copy()
                if semantic.ndim != 2 or semantic.dtype != np.uint8:
                    errors.append(f"{image_id}: formato da máscara semântica inválido.")
                elif not set(np.unique(semantic)).issubset(FIELD_SEMANTIC_CLASSES):
                    errors.append(f"{image_id}: máscara contém IDs de classe inválidos.")
                else:
                    for class_id in FIELD_SEMANTIC_CLASSES:
                        class_pixel_counts[str(class_id)] += int(
                            np.count_nonzero(semantic == class_id)
                        )
                expected_size = (record.get("image_height"), record.get("image_width"))
                if semantic.ndim == 2 and semantic.shape != expected_size:
                    errors.append(
                        f"{image_id}: dimensões da máscara semântica "
                        "diferem da imagem."
                    )
            except (OSError, UnidentifiedImageError) as error:
                errors.append(f"{image_id}: máscara semântica ilegível: {error}")
        if instance_path is not None:
            mask_files_referenced["instance_masks"].add(instance_path.name)
            if instance_path.name != f"{image_id}.png":
                errors.append(f"{image_id}: máscara de instâncias deve ser {image_id}.png.")
            try:
                with Image.open(instance_path) as mask_image:
                    if mask_image.format != "PNG":
                        errors.append(f"{image_id}: máscara de instâncias precisa ser PNG.")
                    instances = np.asarray(mask_image).copy()
                if instances.ndim != 2 or instances.dtype != np.uint16:
                    errors.append(
                        f"{image_id}: máscara de instâncias precisa ser monocromática "
                        "de 16 bits."
                    )
                elif (
                    instances.size
                    and (int(instances.min()) < 0 or int(instances.max()) > 65535)
                ):
                    errors.append(f"{image_id}: IDs de instância fora do intervalo 16-bit.")
                expected_size = (record.get("image_height"), record.get("image_width"))
                if instances.ndim == 2 and instances.shape != expected_size:
                    errors.append(
                        f"{image_id}: dimensões da máscara de instâncias diferem da imagem."
                    )
            except (OSError, UnidentifiedImageError) as error:
                errors.append(f"{image_id}: máscara de instâncias ilegível: {error}")
        if image_id in image_paths_by_id and image_path is not None:
            valid_records.append(record)

    for mask_directory, referenced in mask_files_referenced.items():
        directory = root / mask_directory
        if directory.is_dir():
            for path in directory.glob("*.png"):
                if path.name not in referenced:
                    warnings.append(
                        f"Máscara sem registro correspondente: {mask_directory}/{path.name}."
                    )

    if records and len(valid_records) == len(records) and not errors:
        try:
            validate_dataset(root)
            validate_v2_metadata(root, valid_records)
        except (OSError, ValueError, TypeError, KeyError) as error:
            errors.append(f"Validação estrutural de anotações/máscaras: {error}")

    if valid_records and not errors:
        metadata_groups = _record_group_ids(valid_records, [])
        for first_id, second_id in duplicate_pairs:
            if metadata_groups[first_id] != metadata_groups[second_id]:
                errors.append(
                    f"Possível duplicata {first_id}/{second_id} pertence a grupos "
                    "de origem distintos; reconcilie family/session/origin antes "
                    "de dividir ou treinar."
                )

    split_manifest: dict[str, Any] | None = None
    if write_splits:
        if not valid_records:
            errors.append("Não há registros completos para gerar as divisões.")
        elif not errors:
            try:
                splits, group_by_image = _split_with_duplicate_groups(
                    valid_records, duplicate_pairs, seed
                )
                split_records = {
                    "train": splits.train,
                    "val": splits.val,
                    "test": splits.test,
                }
                split_manifest = {
                    "seed": seed,
                    "method": (
                        "grupos unidos por source_family_id, capture_session_id, "
                        "source_dataset+source_origin_id e duplicatas exatas/"
                        "perceptuais (pHash <= 4)"
                    ),
                    "groups": {
                        split_name: sorted(
                            {
                                group_by_image[record["image_id"]]
                                for record in split_records[split_name]
                            }
                        )
                        for split_name in split_records
                    },
                    "image_ids": {
                        split_name: [
                            record["image_id"]
                            for record in split_records[split_name]
                        ]
                        for split_name in split_records
                    },
                }
                split_manifest_path = root / "results" / "train_val_test_split.json"
                split_manifest["path"] = str(
                    split_manifest_path.relative_to(root).as_posix()
                )
                split_manifest_path.parent.mkdir(parents=True, exist_ok=True)
                split_manifest_path.write_text(
                    json.dumps(split_manifest, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
            except ValueError as error:
                errors.append(f"Não foi possível gerar divisões sem vazamento: {error}")

    if not image_paths and not records and not errors:
        status = "empty"
    else:
        status = "ready" if not errors else "invalid"
    return {
        "status": status,
        "ready_for_training": status == "ready",
        "dataset_root": str(root),
        "image_count": len(image_paths),
        "annotation_count": len(records),
        "errors": errors,
        "warnings": warnings,
        "class_pixel_counts": class_pixel_counts,
        "duplicate_candidates": duplicate_candidates,
        "split": split_manifest,
    }
