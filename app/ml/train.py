import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
from typing import Sequence

import yaml

from app.core.config import PROJECT_ROOT
from app.ml.dataset import validate_dataset

DEFAULT_DATASET_CONFIG = PROJECT_ROOT / "datasets" / "soja.yaml"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "models" / "runs"
DEFAULT_BASE_MODEL = "yolo26n.pt"


def _parse_args(arguments: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Treina e avalia um detector YOLO para grãos de soja."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATASET_CONFIG)
    parser.add_argument("--model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default=None, help="Índice da GPU, `cpu` ou `mps`.")
    return parser.parse_args(arguments)


def train_detector(arguments: Sequence[str] | None = None) -> Path:
    options = _parse_args(arguments)
    if options.epochs < 1 or options.imgsz < 32 or options.batch < 1:
        raise ValueError("epochs e batch devem ser positivos; imgsz deve ser pelo menos 32.")

    _, dataset_config = validate_dataset(options.data)
    output_directory = options.output
    if not output_directory.is_absolute():
        output_directory = PROJECT_ROOT / output_directory
    run_name = f"soja-{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}"

    try:
        from ultralytics import YOLO
    except ImportError as error:
        raise RuntimeError(
            "Instale as dependências do projeto antes de iniciar o treinamento."
        ) from error

    with tempfile.TemporaryDirectory(prefix="moqpa-yolo-") as temporary_directory:
        normalized_config_path = Path(temporary_directory) / "soja.yaml"
        normalized_config_path.write_text(
            yaml.safe_dump(dataset_config, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        model = YOLO(options.model)
        model.train(
            data=str(normalized_config_path),
            epochs=options.epochs,
            imgsz=options.imgsz,
            batch=options.batch,
            device=options.device,
            seed=42,
            deterministic=True,
            project=str(output_directory),
            name=run_name,
            exist_ok=False,
        )
        best_weights = output_directory / run_name / "weights" / "best.pt"
        if not best_weights.is_file():
            raise RuntimeError(
                f"O treinamento terminou sem produzir os pesos esperados: {best_weights}"
            )
        evaluation_model = YOLO(str(best_weights))
        metrics = evaluation_model.val(
            data=str(normalized_config_path),
            split="test",
            imgsz=options.imgsz,
            plots=True,
        )
    print(f"Pesos treinados: {best_weights}")
    print(f"Métricas no conjunto de teste: {json.dumps(metrics.results_dict, default=float)}")
    return best_weights


def main() -> None:
    try:
        train_detector()
    except ValueError as error:
        raise SystemExit(f"Erro na configuração do treinamento: {error}") from error


if __name__ == "__main__":
    main()
