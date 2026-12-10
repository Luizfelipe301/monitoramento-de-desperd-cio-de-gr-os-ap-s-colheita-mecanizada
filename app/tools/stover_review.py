import json
import os
import re
import tempfile
import threading
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict

from app.core.config import PROJECT_ROOT

STAGING_ROOT = PROJECT_ROOT / "datasets" / "external" / "stover_moqpa_staging"
SOURCE_ROOT = PROJECT_ROOT / "datasets" / "external" / "stover_extracted"
STATIC_DIR = PROJECT_ROOT / "app" / "static"
IMAGE_ID_PATTERN = re.compile(r"^50\d{4}$")
REVIEW_STATUSES = {"approved", "rejected", "pending"}
MASK_COLORS = np.asarray(
    (
        (120, 130, 122),
        (56, 214, 139),
        (244, 170, 92),
    ),
    dtype=np.uint8,
)


class ReviewDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["approved", "rejected", "pending"]


def _read_candidates(staging_root: Path, source_root: Path) -> dict[str, dict[str, str]]:
    manifest_path = staging_root / "integration_manifest.jsonl"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Stover integration manifest not found: {manifest_path}")

    candidates: dict[str, dict[str, str]] = {}
    for line_number, line in enumerate(
        manifest_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(
                f"Invalid JSON on line {line_number} of {manifest_path}."
            ) from error
        image_id = record.get("image_id")
        stover_id = record.get("stover_id")
        if (
            not isinstance(image_id, str)
            or IMAGE_ID_PATTERN.fullmatch(image_id) is None
            or not isinstance(stover_id, str)
            or re.fullmatch(r"\d{4}", stover_id) is None
            or image_id != f"50{stover_id}"
            or image_id in candidates
        ):
            raise ValueError(f"Invalid or duplicate candidate ID on line {line_number}.")
        if (
            record.get("source_classes_present") != [0]
            or record.get("eligible_for_training") is not False
        ):
            raise ValueError(
                f"Candidate {image_id} is not a pending soil-only review item."
            )

        candidate_image = staging_root / "VOC2007" / "JPEGImages" / f"{image_id}.jpg"
        candidate_mask = (
            staging_root / "VOC2007" / "SegmentationClass" / f"{image_id}.png"
        )
        source_image = source_root / "image_data" / f"image_{stover_id}.jpg"
        source_mask = source_root / "label_data" / f"label_{stover_id}.png"
        for path in (candidate_image, candidate_mask, source_image, source_mask):
            if not path.is_file():
                raise FileNotFoundError(f"Review asset is missing: {path}")
        candidates[image_id] = {
            "image_id": image_id,
            "stover_id": stover_id,
            "source_image_filename": source_image.name,
            "source_mask_filename": source_mask.name,
            "candidate_image": str(candidate_image),
            "candidate_mask": str(candidate_mask),
            "source_image": str(source_image),
            "source_mask": str(source_mask),
        }

    if not candidates:
        raise ValueError(f"No Stover candidates found in {manifest_path}.")
    return dict(sorted(candidates.items()))


def _default_review_manifest(candidate_ids: list[str]) -> dict[str, object]:
    return {
        "schema_version": 1,
        "updated_at": None,
        "items": {
            image_id: {"status": "pending", "updated_at": None}
            for image_id in candidate_ids
        },
    }


def _load_review_manifest(
    manifest_path: Path, candidate_ids: list[str]
) -> dict[str, object]:
    if not manifest_path.exists():
        return _default_review_manifest(candidate_ids)

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise HTTPException(
            status_code=500,
            detail=f"Review manifest is not valid JSON: {manifest_path}",
        ) from error
    if (
        not isinstance(manifest, dict)
        or manifest.get("schema_version") != 1
        or not isinstance(manifest.get("items"), dict)
        or set(manifest["items"]) != set(candidate_ids)
    ):
        raise HTTPException(
            status_code=500,
            detail="Review manifest schema or candidate IDs do not match.",
        )
    for image_id, item in manifest["items"].items():
        if (
            not isinstance(item, dict)
            or item.get("status") not in REVIEW_STATUSES
            or (
                item.get("updated_at") is not None
                and not isinstance(item.get("updated_at"), str)
            )
        ):
            raise HTTPException(
                status_code=500,
                detail=f"Review manifest entry is invalid for {image_id}.",
            )
    return manifest


def _save_review_manifest(manifest_path: Path, manifest: dict[str, object]) -> None:
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=manifest_path.parent,
            prefix=".review_manifest.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            json.dump(manifest, temporary_file, ensure_ascii=False, indent=2)
            temporary_file.write("\n")
        os.replace(temporary_path, manifest_path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _counts(manifest: dict[str, object]) -> dict[str, int]:
    items = manifest["items"]
    statuses = [item["status"] for item in items.values()]
    return {
        "approved": statuses.count("approved"),
        "rejected": statuses.count("rejected"),
        "pending": statuses.count("pending"),
        "total": len(statuses),
    }


def _colored_mask(mask_path: Path) -> tuple[bytes, np.ndarray]:
    from PIL import Image

    with Image.open(mask_path) as source_mask:
        labels = np.asarray(source_mask.convert("L"), dtype=np.uint8)
    if labels.size == 0 or int(labels.max()) >= len(MASK_COLORS):
        raise HTTPException(
            status_code=500,
            detail=f"Stover mask contains unexpected class values: {mask_path.name}",
        )
    visualization = Image.fromarray(MASK_COLORS[labels], mode="RGB")
    output = BytesIO()
    visualization.save(output, format="PNG")
    return output.getvalue(), labels


def _overlay(image_path: Path, mask_path: Path) -> bytes:
    from PIL import Image

    _, labels = _colored_mask(mask_path)
    with Image.open(image_path) as source_image:
        image = source_image.convert("RGB")
    if image.size != labels.shape[::-1]:
        raise HTTPException(
            status_code=500,
            detail=f"Stover image and mask dimensions do not match: {image_path.name}",
        )
    mask_image = Image.fromarray(MASK_COLORS[labels], mode="RGB")
    output = BytesIO()
    Image.blend(image, mask_image, alpha=0.42).save(output, format="PNG")
    return output.getvalue()


def create_app(
    staging_root: Path = STAGING_ROOT,
    source_root: Path = SOURCE_ROOT,
    static_dir: Path = STATIC_DIR,
) -> FastAPI:
    staging_root = staging_root.resolve()
    source_root = source_root.resolve()
    static_dir = static_dir.resolve()
    candidates = _read_candidates(staging_root, source_root)
    candidate_ids = list(candidates)
    review_manifest_path = staging_root / "review_manifest.json"
    review_page_path = static_dir / "stover_review.html"
    manifest_lock = threading.Lock()

    app = FastAPI(title="MOQPA Stover image review", docs_url=None, redoc_url=None)
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

    @app.get("/", response_class=HTMLResponse)
    def review_page() -> HTMLResponse:
        return HTMLResponse(review_page_path.read_text(encoding="utf-8"))

    @app.get("/api/items")
    def list_items() -> dict[str, object]:
        with manifest_lock:
            manifest = _load_review_manifest(review_manifest_path, candidate_ids)
        review_items = []
        for image_id, candidate in candidates.items():
            decision = manifest["items"][image_id]
            review_items.append(
                {
                    "image_id": image_id,
                    "stover_id": candidate["stover_id"],
                    "source_image_filename": candidate["source_image_filename"],
                    "source_mask_filename": candidate["source_mask_filename"],
                    "status": decision["status"],
                    "updated_at": decision["updated_at"],
                    "image_url": f"/api/items/{image_id}/image",
                    "mask_url": f"/api/items/{image_id}/mask",
                    "overlay_url": f"/api/items/{image_id}/overlay",
                }
            )
        return {"items": review_items, "counts": _counts(manifest)}

    @app.put("/api/items/{image_id}")
    def save_decision(image_id: str, decision: ReviewDecision) -> dict[str, object]:
        if image_id not in candidates:
            raise HTTPException(status_code=404, detail="Unknown Stover candidate.")
        with manifest_lock:
            manifest = _load_review_manifest(review_manifest_path, candidate_ids)
            updated_at = datetime.now(timezone.utc).isoformat()
            manifest["items"][image_id] = {
                "status": decision.status,
                "updated_at": updated_at,
            }
            manifest["updated_at"] = updated_at
            _save_review_manifest(review_manifest_path, manifest)
            counts = _counts(manifest)
        return {
            "image_id": image_id,
            "status": decision.status,
            "updated_at": updated_at,
            "counts": counts,
        }

    def get_candidate(image_id: str) -> dict[str, str]:
        candidate = candidates.get(image_id)
        if candidate is None:
            raise HTTPException(status_code=404, detail="Unknown Stover candidate.")
        return candidate

    @app.get("/api/items/{image_id}/image")
    def candidate_image(image_id: str) -> FileResponse:
        candidate = get_candidate(image_id)
        return FileResponse(candidate["candidate_image"], media_type="image/jpeg")

    @app.get("/api/items/{image_id}/mask")
    def source_mask(image_id: str) -> Response:
        candidate = get_candidate(image_id)
        visualization, _ = _colored_mask(Path(candidate["source_mask"]))
        return Response(content=visualization, media_type="image/png")

    @app.get("/api/items/{image_id}/overlay")
    def source_overlay(image_id: str) -> Response:
        candidate = get_candidate(image_id)
        return Response(
            content=_overlay(
                Path(candidate["candidate_image"]),
                Path(candidate["source_mask"]),
            ),
            media_type="image/png",
        )

    return app


def main() -> None:
    import uvicorn

    uvicorn.run(create_app(), host="127.0.0.1", port=8765, log_level="info")


if __name__ == "__main__":
    main()
