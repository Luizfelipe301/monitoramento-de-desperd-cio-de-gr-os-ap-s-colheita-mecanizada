import argparse
from datetime import datetime, timezone
import json
import pickle
from pathlib import Path
import random
from typing import Sequence

import numpy as np
import torch
from torch import nn
from torch.utils.data import (
    ConcatDataset,
    DataLoader,
    Dataset,
    WeightedRandomSampler,
)

from app.core.config import PROJECT_ROOT
from app.experiments.field_validation.dataset import (
    ANNOTATION_TEMPLATE_NAME,
    FieldSoybeanSegmentationDataset,
    split_records_by_family,
    validate_dataset,
    validate_v2_metadata,
)
from app.ml.segmentation_dataset import (
    CLASS_NAMES,
    DatasetSplits,
    SoybeanSegmentationDataset,
    split_by_source,
    validate_voc_dataset,
)
from app.ml.segmentation_model import SmallSoybeanUNet

DEFAULT_DATASET_ROOT = (
    PROJECT_ROOT
    / "Mechanical-harvest Soybean Images Dataset"
    / "VOC2007"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "models" / "runs" / "segmentation"


def _parse_args(arguments: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Treina e avalia um segmentador semântico para imagens de soja."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default=None, help="Dispositivo PyTorch, por exemplo cpu ou cuda.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--field-data",
        type=Path,
        help="Dataset de fotos de campo anotadas; divide as famílias separadamente.",
    )
    parser.add_argument(
        "--field-fraction",
        type=float,
        default=0.5,
        help="Fração de amostras de campo por época ao combinar VOC e campo.",
    )
    parser.add_argument(
        "--initial-checkpoint",
        type=Path,
        help="Checkpoint U-Net de quatro classes para ajuste fino.",
    )
    return parser.parse_args(arguments)


def _loader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    seed: int,
    sample_weights: list[float] | None = None,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    sampler = (
        WeightedRandomSampler(
            sample_weights,
            num_samples=len(dataset),
            replacement=True,
            generator=generator,
        )
        if sample_weights is not None
        else None
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=0,
        generator=generator,
    )


def _evaluate(
    model: SmallSoybeanUNet, loader: DataLoader, device: torch.device
) -> dict[str, object]:
    model.eval()
    confusion = torch.zeros(
        (len(CLASS_NAMES), len(CLASS_NAMES)), dtype=torch.int64, device=device
    )
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            predictions = model(images).argmax(dim=1)
            encoded = labels.reshape(-1) * len(CLASS_NAMES) + predictions.reshape(-1)
            confusion += torch.bincount(
                encoded, minlength=len(CLASS_NAMES) ** 2
            ).reshape(len(CLASS_NAMES), len(CLASS_NAMES))

    true_positives = confusion.diag()
    unions = confusion.sum(dim=0) + confusion.sum(dim=1) - true_positives
    iou_values = [
        float(true_positives[index] / unions[index]) if unions[index] else None
        for index in range(len(CLASS_NAMES))
    ]
    foreground_ious = [value for value in iou_values[1:] if value is not None]
    total = int(confusion.sum())
    return {
        "pixel_accuracy": float(true_positives.sum() / total) if total else 0.0,
        "mean_iou": (
            float(np.mean([value for value in iou_values if value is not None]))
            if any(value is not None for value in iou_values)
            else 0.0
        ),
        "mean_iou_foreground": (
            float(np.mean(foreground_ious)) if foreground_ious else 0.0
        ),
        "iou_by_class": dict(zip(CLASS_NAMES, iou_values)),
    }


def _class_weights(
    loader: DataLoader, class_count: int, device: torch.device
) -> torch.Tensor:
    counts = np.zeros(class_count, dtype=np.int64)
    for _, labels in loader:
        labels_array = labels.cpu().numpy().ravel()
        counts += np.bincount(labels_array, minlength=class_count)
    positive_counts = counts[counts > 0]
    median_frequency = (
        float(np.median(positive_counts)) if len(positive_counts) else 1.0
    )
    weights = np.ones(class_count, dtype=np.float32)
    for class_id, count in enumerate(counts):
        if count > 0:
            weights[class_id] = median_frequency / np.sqrt(float(count))
    weights = np.clip(weights, 0.5, 4.0)
    weights /= weights.mean()
    return torch.from_numpy(weights).to(device)


def _train_epoch(
    model: SmallSoybeanUNet,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    sample_count = 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()
        batch_count = len(images)
        total_loss += float(loss.detach()) * batch_count
        sample_count += batch_count
    return total_loss / sample_count if sample_count else 0.0


def _source_groups(splits: DatasetSplits) -> dict[str, list[str]]:
    return {
        name: sorted({image_id[:4] for image_id in image_ids})
        for name, image_ids in zip(("train", "val", "test"), splits)
    }


def train_segmenter(arguments: Sequence[str] | None = None) -> Path:
    options = _parse_args(arguments)
    if options.epochs < 1 or options.batch < 1 or options.imgsz < 32:
        raise ValueError("epochs e batch devem ser positivos; imgsz deve ser pelo menos 32.")
    if options.seed < 0:
        raise ValueError("seed não pode ser negativo.")
    if not 0 < options.field_fraction < 1:
        raise ValueError("field_fraction deve estar entre 0 e 1.")

    dataset_root = options.data.resolve()
    image_ids = validate_voc_dataset(dataset_root)
    splits = split_by_source(image_ids, seed=options.seed)
    voc_source_groups = _source_groups(splits)
    voc_group_sets = [
        set(voc_source_groups[name]) for name in ("train", "val", "test")
    ]
    if any(
        voc_group_sets[left] & voc_group_sets[right]
        for left, right in ((0, 1), (0, 2), (1, 2))
    ):
        raise RuntimeError(
            "A divisão VOC de treino, validação e teste contém origem compartilhada."
        )

    voc_train_dataset = SoybeanSegmentationDataset(
        dataset_root,
        splits.train,
        options.imgsz,
        augment=True,
        seed=options.seed,
    )
    voc_val_dataset = SoybeanSegmentationDataset(
        dataset_root, splits.val, options.imgsz
    )
    voc_test_dataset = SoybeanSegmentationDataset(
        dataset_root, splits.test, options.imgsz
    )
    field_datasets: dict[str, FieldSoybeanSegmentationDataset] = {}
    field_source_groups: dict[str, list[str]] = {
        "train": [],
        "val": [],
        "test": [],
    }
    field_split_provenance: dict[str, dict[str, list[str]]] = {
        name: {"capture_sessions": [], "source_origins": []}
        for name in ("train", "val", "test")
    }
    if options.field_data is not None:
        field_root = options.field_data.resolve()
        validate_dataset(field_root)
        annotation_paths = sorted((field_root / "annotations").glob("*.json"))
        field_records = [
            json.loads(path.read_text(encoding="utf-8"))
            for path in annotation_paths
            if path.name != ANNOTATION_TEMPLATE_NAME
        ]
        if not field_records:
            raise ValueError("O dataset de campo não contém registros.")
        if any(record.get("schema_version") == 4 for record in field_records):
            validate_v2_metadata(field_root, field_records)
        field_splits = split_records_by_family(field_records, seed=options.seed)
        records_by_split = {
            "train": field_splits.train,
            "val": field_splits.val,
            "test": field_splits.test,
        }
        family_sets = {
            name: sorted(
                {
                    record.get("source_family_id", record["image_id"])
                    for record in records
                }
            )
            for name, records in records_by_split.items()
        }
        field_group_sets = [
            set(family_sets[name]) for name in ("train", "val", "test")
        ]
        if any(
            field_group_sets[left] & field_group_sets[right]
            for left, right in ((0, 1), (0, 2), (1, 2))
        ):
            raise RuntimeError(
                "A divisão de campo contém famílias compartilhadas."
            )
        field_source_groups = family_sets
        field_split_provenance = {
            name: {
                "capture_sessions": sorted(
                    {
                        record["capture_session_id"]
                        for record in records
                        if record.get("capture_session_id") is not None
                    }
                ),
                "source_origins": sorted(
                    {
                        f"{record.get('source_dataset', 'local_field')}:"
                        f"{record['source_origin_id']}"
                        for record in records
                        if record.get("source_origin_id") is not None
                    }
                ),
            }
            for name, records in records_by_split.items()
        }
        for split_name, records in records_by_split.items():
            annotated_records = [
                record for record in records if record.get("semantic_mask_file")
            ]
            if not annotated_records:
                raise ValueError(
                    f"O conjunto de {split_name} de campo não tem máscaras "
                    "semânticas anotadas; adicione imagens anotadas de outras "
                    "famílias ou revise a divisão antes de treinar."
                )
            field_datasets[split_name] = FieldSoybeanSegmentationDataset(
                field_root, annotated_records, options.imgsz
            )

    train_dataset: Dataset = voc_train_dataset
    val_dataset: Dataset = voc_val_dataset
    test_dataset: Dataset = voc_test_dataset
    field_sample_weights: list[float] | None = None
    field_validation_dataset: Dataset | None = None
    field_test_dataset: Dataset | None = None
    if field_datasets:
        field_train_dataset = field_datasets["train"]
        field_validation_dataset = field_datasets["val"]
        field_test_dataset = field_datasets["test"]
        train_dataset = ConcatDataset((voc_train_dataset, field_train_dataset))
        val_dataset = ConcatDataset((voc_val_dataset, field_validation_dataset))
        test_dataset = ConcatDataset((voc_test_dataset, field_test_dataset))
        field_sample_weights = [
            (1 - options.field_fraction) / len(voc_train_dataset)
        ] * len(voc_train_dataset) + [
            options.field_fraction / len(field_train_dataset)
        ] * len(field_train_dataset)

    train_loader = _loader(
        train_dataset,
        options.batch,
        True,
        options.seed,
        field_sample_weights,
    )
    val_loader = _loader(val_dataset, options.batch, False, options.seed)
    test_loader = _loader(test_dataset, options.batch, False, options.seed)
    field_validation_loader = (
        _loader(
            field_validation_dataset,
            options.batch,
            False,
            options.seed,
        )
        if field_validation_dataset is not None
        else None
    )
    field_test_loader = (
        _loader(field_test_dataset, options.batch, False, options.seed)
        if field_test_dataset is not None
        else None
    )

    random.seed(options.seed)
    np.random.seed(options.seed)
    torch.manual_seed(options.seed)
    device = torch.device(
        options.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model = SmallSoybeanUNet().to(device)
    initial_path: Path | None = None
    if options.initial_checkpoint is not None:
        initial_path = options.initial_checkpoint.resolve()
        try:
            initial_checkpoint = torch.load(
                initial_path, map_location="cpu", weights_only=True
            )
        except (
            OSError,
            EOFError,
            pickle.UnpicklingError,
            RuntimeError,
            ValueError,
        ) as error:
            raise ValueError(
                f"Não foi possível carregar checkpoint inicial: {initial_path}"
            ) from error
        if not isinstance(initial_checkpoint, dict):
            raise ValueError("O checkpoint inicial não é um dicionário válido.")
        checkpoint_classes = initial_checkpoint.get("class_names")
        if (
            not isinstance(checkpoint_classes, (list, tuple))
            or tuple(checkpoint_classes) != CLASS_NAMES
            or not isinstance(initial_checkpoint.get("model_state_dict"), dict)
        ):
            raise ValueError(
                "O checkpoint inicial precisa conter a arquitetura MOQPA "
                "e as quatro classes esperadas."
            )
        try:
            model.load_state_dict(initial_checkpoint["model_state_dict"])
        except RuntimeError as error:
            raise ValueError(
                "A arquitetura do checkpoint inicial não corresponde à U-Net."
            ) from error
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss(
        weight=_class_weights(train_loader, len(CLASS_NAMES), device)
    )

    output_directory = options.output
    if not output_directory.is_absolute():
        output_directory = PROJECT_ROOT / output_directory
    run_name = f"soja-segmentacao-{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}"
    run_directory = output_directory / run_name
    run_directory.mkdir(parents=True, exist_ok=False)
    checkpoint_path = run_directory / "best.pt"
    best_score = float("-inf")
    source_groups = {
        "voc": voc_source_groups,
        "field": field_source_groups,
    }

    for epoch in range(1, options.epochs + 1):
        train_loss = _train_epoch(model, train_loader, optimizer, criterion, device)
        val_metrics = _evaluate(model, val_loader, device)
        field_val_metrics = (
            _evaluate(model, field_validation_loader, device)
            if field_validation_loader is not None
            else None
        )
        selected_metrics = field_val_metrics or val_metrics
        val_score = float(selected_metrics["mean_iou_foreground"])
        print(
            f"Época {epoch}/{options.epochs} "
            f"loss={train_loss:.4f} val_mIoU_foreground={val_score:.4f}"
        )
        if val_score > best_score:
            best_score = val_score
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_names": CLASS_NAMES,
                    "image_size": options.imgsz,
                    "seed": options.seed,
                    "source_groups": source_groups,
                    "field_split_provenance": field_split_provenance,
                    "validation_metrics": val_metrics,
                    "field_validation_metrics": field_val_metrics,
                    "initial_checkpoint": (
                        str(initial_path)
                        if options.initial_checkpoint is not None
                        else None
                    ),
                    "field_fraction": (
                        options.field_fraction if field_datasets else None
                    ),
                },
                checkpoint_path,
            )

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_metrics = _evaluate(model, test_loader, device)
    field_test_metrics = (
        _evaluate(model, field_test_loader, device)
        if field_test_loader is not None
        else None
    )
    report = {
        "checkpoint": str(checkpoint_path),
        "classes": CLASS_NAMES,
        "images": {
            "train": len(train_dataset),
            "val": len(val_dataset),
            "test": len(test_dataset),
            "field_train": len(field_datasets.get("train", [])),
            "field_val": len(field_datasets.get("val", [])),
            "field_test": len(field_datasets.get("test", [])),
        },
        "source_groups": source_groups,
        "source_group_counts": {
            source: {
                name: len(groups) for name, groups in split_groups.items()
            }
            for source, split_groups in source_groups.items()
        },
        "validation": checkpoint["validation_metrics"],
        "field_validation": checkpoint["field_validation_metrics"],
        "test": test_metrics,
        "field_test": field_test_metrics,
        "initial_checkpoint": checkpoint["initial_checkpoint"],
        "field_fraction": checkpoint["field_fraction"],
    }
    (run_directory / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Pesos treinados: {checkpoint_path}")
    print(f"Métricas no conjunto de teste: {json.dumps(test_metrics, ensure_ascii=False)}")
    return checkpoint_path


def main() -> None:
    try:
        train_segmenter()
    except ValueError as error:
        raise SystemExit(f"Erro na configuração do treinamento: {error}") from error


if __name__ == "__main__":
    main()
