from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
from PIL import Image

from app.experiments.field_validation.dataset import (
    FIELD_SCENARIO_GROUPS,
    HARD_NEGATIVE_TYPES,
    GRAIN_ARRANGEMENT_CATEGORIES,
    LIGHTING_CATEGORIES,
    SURFACE_CATEGORIES,
    import_labelme_annotation,
    load_record,
    load_reference_masks,
    register_image,
    validate_dataset,
)
from app.experiments.field_validation.evaluation import (
    binary_metrics,
    connected_component_labels,
    distance_transform_labels,
    instance_metrics,
    time_algorithm,
    watershed_labels,
)
from app.experiments.field_validation.knn_resolution import (
    load_experiment_image,
    segment_original_resolution,
    segment_reduced_resolution,
)
from app.experiments.field_validation.intake import validate_field_training_intake
from app.experiments.field_validation.model_evaluation import evaluate_field_models
from app.schemas.analysis import PixelSample


def _samples_from_json(path: Path) -> list[PixelSample]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("O arquivo de amostras deve conter uma lista JSON.")
    return [PixelSample.model_validate(item) for item in data]


def _save_mask(path: Path, mask: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((mask > 0).astype(np.uint8) * 255).save(path)


def _save_instances(path: Path, labels: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(labels.astype(np.uint16)).save(path)


def _compare(args: argparse.Namespace) -> None:
    root = args.dataset_root.resolve()
    record = load_record(root, args.image_id)
    image_path = (root / record["image_file"]).resolve()
    image = load_experiment_image(image_path)
    samples = _samples_from_json(args.samples)
    result_directory = args.output.resolve() / args.image_id
    result_directory.mkdir(parents=True, exist_ok=True)

    reduced_mask, reduced_seconds = segment_reduced_resolution(image, samples)
    original_mask, original_seconds, feature_tile_bytes = segment_original_resolution(
        image, samples, tile_size=args.tile_size
    )
    _save_mask(result_directory / "knn_400_mask.png", reduced_mask)
    _save_mask(result_directory / "knn_original_mask.png", original_mask)
    reduced_component_count, _ = cv2.connectedComponents(
        (reduced_mask > 0).astype(np.uint8), connectivity=8
    )
    original_component_count, _ = cv2.connectedComponents(
        (original_mask > 0).astype(np.uint8), connectivity=8
    )

    semantic_reference, instance_reference = load_reference_masks(root, record)
    semantic_metrics: dict[str, dict[str, float | int | None]] | None = None
    if semantic_reference is not None:
        reduced_reference = np.asarray(
            Image.fromarray(semantic_reference.astype(np.uint8)).resize(
                (reduced_mask.shape[1], reduced_mask.shape[0]),
                Image.Resampling.NEAREST,
            )
        )
        semantic_metrics = {
            "400px": binary_metrics(reduced_mask, reduced_reference),
            "original": binary_metrics(original_mask, semantic_reference),
        }

    methods = {
        "connected_components": time_algorithm(
            connected_component_labels, original_mask, min_area=args.min_area
        ),
        "distance_transform": time_algorithm(
            distance_transform_labels,
            original_mask,
            min_area=args.min_area,
            min_distance=args.seed_distance,
            min_peak_height=args.min_peak_height,
        ),
        "watershed": time_algorithm(
            watershed_labels,
            original_mask,
            np.asarray(image, dtype=np.uint8),
            min_area=args.min_area,
            min_distance=args.seed_distance,
            min_peak_height=args.min_peak_height,
        ),
    }
    algorithm_metrics: dict[str, object] = {}
    for name, (labels, elapsed_seconds) in methods.items():
        _save_instances(result_directory / f"{name}_labels.png", labels)
        algorithm_metrics[name] = {
            "object_count": int(labels.max()),
            "processing_seconds": elapsed_seconds,
            "instance_metrics": (
                instance_metrics(
                    labels,
                    instance_reference,
                    iou_threshold=args.iou_threshold,
                )
                if instance_reference is not None
                else None
            ),
        }

    report = {
        "image_id": args.image_id,
        "image_resolution": [image.width, image.height],
        "mask_400_resolution": [reduced_mask.shape[1], reduced_mask.shape[0]],
        "knn": {
            "400px_processing_seconds": reduced_seconds,
            "original_processing_seconds": original_seconds,
            "400px_connected_components": reduced_component_count - 1,
            "original_connected_components": original_component_count - 1,
            "original_max_feature_tile_bytes": feature_tile_bytes,
            "tile_size": args.tile_size,
            "semantic_pixel_metrics": semantic_metrics,
        },
        "object_algorithms": {
            "input": "k-NN em resolução original; resultados são experimentais",
            "minimum_area_pixels": args.min_area,
            "seed_min_distance_pixels": args.seed_distance,
            "seed_min_peak_height_pixels": args.min_peak_height,
            "instance_reference_available": instance_reference is not None,
            "instance_reference_count": (
                int(len(np.unique(instance_reference)) - 1)
                if instance_reference is not None
                else None
            ),
            "metrics": algorithm_metrics,
        },
        "limitations": [
            "Componentes e regiões previstas não equivalem necessariamente a grãos.",
            "Sem máscara individual real, falsos positivos, uniões e fragmentações não são avaliados.",
            "As amostras manuais do k-NN tornam a métrica dependente do operador.",
        ],
    }
    (result_directory / "comparison.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


def _evaluate_models(args: argparse.Namespace) -> None:
    report = evaluate_field_models(
        dataset_root=args.dataset_root,
        baseline_checkpoint=args.baseline,
        candidate_checkpoint=args.candidate,
        split=args.split,
        seed=args.seed,
    )
    output_path = args.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


def _parse_args(arguments: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ferramentas experimentais de validação de fotos de campo MOQPA."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    register = commands.add_parser("register", help="Registra uma foto no dataset.")
    register.add_argument("--image", type=Path, required=True)
    register.add_argument("--image-id", required=True)
    register.add_argument("--family-id")
    register.add_argument("--source-dataset", default="local_field")
    register.add_argument("--source-origin-id")
    register.add_argument("--capture-session-id")
    register.add_argument(
        "--scenario-group", choices=FIELD_SCENARIO_GROUPS, default="unassigned"
    )
    register.add_argument(
        "--hard-negative-types",
        nargs="*",
        choices=HARD_NEGATIVE_TYPES,
        default=[],
    )
    register.add_argument(
        "--surface", choices=SURFACE_CATEGORIES, default="unrecorded"
    )
    register.add_argument(
        "--lighting", choices=LIGHTING_CATEGORIES, default="unrecorded"
    )
    register.add_argument(
        "--arrangement",
        choices=GRAIN_ARRANGEMENT_CATEGORIES,
        default="unrecorded",
        help="Predominância de grãos isolados, encostados ou mistos.",
    )
    register.add_argument("--camera", default="")
    register.add_argument("--distance-cm", type=float)
    register.add_argument("--surface-details", default="")
    register.add_argument("--lighting-details", default="")
    register.add_argument("--notes", default="")
    register.add_argument(
        "--dataset-root", type=Path, default=Path("datasets/field_validation")
    )

    labelme = commands.add_parser(
        "import-labelme", help="Importa polígonos individuais exportados pelo LabelMe."
    )
    labelme.add_argument("--labelme-json", type=Path, required=True)
    labelme.add_argument("--image-id", required=True)
    labelme.add_argument("--intact-label", default="grao_intacto")
    labelme.add_argument("--broken-label", default="grao_quebrado")
    labelme.add_argument(
        "--dataset-root", type=Path, default=Path("datasets/field_validation")
    )

    validate = commands.add_parser("validate", help="Valida imagens e anotações.")
    validate.add_argument(
        "--dataset-root", type=Path, default=Path("datasets/field_validation")
    )

    validate_training = commands.add_parser(
        "validate-training-data",
        help="Verifica a prontidão do dataset e o isolamento das divisões.",
    )
    validate_training.add_argument(
        "--dataset-root", type=Path, default=Path("datasets/field_validation")
    )
    validate_training.add_argument(
        "--write-splits",
        action="store_true",
        help="Gera divisões train/val/test por grupos em results/.",
    )
    validate_training.add_argument("--seed", type=int, default=42)

    compare = commands.add_parser(
        "compare", help="Compara resolução do k-NN e algoritmos de objetos."
    )
    compare.add_argument("--image-id", required=True)
    compare.add_argument("--samples", type=Path, required=True)
    compare.add_argument(
        "--output", type=Path, default=Path("datasets/field_validation/results")
    )
    compare.add_argument(
        "--dataset-root", type=Path, default=Path("datasets/field_validation")
    )
    compare.add_argument("--tile-size", type=int, default=512)
    compare.add_argument("--min-area", type=int, default=6)
    compare.add_argument("--seed-distance", type=int, default=12)
    compare.add_argument("--min-peak-height", type=float, default=3.0)
    compare.add_argument("--iou-threshold", type=float, default=0.5)

    evaluate = commands.add_parser(
        "evaluate-models",
        help="Compara checkpoints em fotos anotadas, isoladas por origem.",
    )
    evaluate.add_argument(
        "--dataset-root", type=Path, default=Path("datasets/field_validation")
    )
    evaluate.add_argument(
        "--baseline",
        type=Path,
        default=Path("models/production/soybean_unet_4class.pt"),
    )
    evaluate.add_argument("--candidate", type=Path)
    evaluate.add_argument("--split", choices=("val", "test"), default="test")
    evaluate.add_argument("--seed", type=int, default=42)
    evaluate.add_argument(
        "--output",
        type=Path,
        default=Path(
            "datasets/field_validation/results/model_comparison.json"
        ),
    )
    return parser.parse_args(arguments)


def main(arguments: Sequence[str] | None = None) -> None:
    args = _parse_args(arguments)
    if args.command == "register":
        print(
            register_image(
                args.image,
                args.dataset_root,
                args.image_id,
                source_family_id=args.family_id,
                source_dataset=args.source_dataset,
                source_origin_id=args.source_origin_id,
                capture_session_id=args.capture_session_id,
                scenario_group=args.scenario_group,
                hard_negative_types=args.hard_negative_types,
                surface_category=args.surface,
                lighting_category=args.lighting,
                grain_arrangement_category=args.arrangement,
                camera=args.camera,
                distance_cm=args.distance_cm,
                surface_details=args.surface_details,
                lighting_details=args.lighting_details,
                notes=args.notes,
            )
        )
    elif args.command == "import-labelme":
        print(
            import_labelme_annotation(
                args.dataset_root,
                args.image_id,
                args.labelme_json,
                intact_label=args.intact_label,
                broken_label=args.broken_label,
            )
        )
    elif args.command == "validate":
        reports = validate_dataset(args.dataset_root)
        print("\n".join(reports) if reports else "Nenhuma anotação encontrada.")
    elif args.command == "validate-training-data":
        report = validate_field_training_intake(
            args.dataset_root,
            write_splits=args.write_splits,
            seed=args.seed,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if report["status"] == "invalid":
            raise SystemExit(1)
    elif args.command == "compare":
        _compare(args)
    elif args.command == "evaluate-models":
        _evaluate_models(args)


if __name__ == "__main__":
    main()
