import json
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from app.tools.stover_review import create_app


def _review_app(tmp_path: Path):
    staging_root = tmp_path / "staging"
    source_root = tmp_path / "source"
    static_dir = tmp_path / "static"
    image_id = "500001"
    stover_id = "0001"
    (staging_root / "VOC2007" / "JPEGImages").mkdir(parents=True)
    (staging_root / "VOC2007" / "SegmentationClass").mkdir(parents=True)
    source_image_dir = source_root / "image_data"
    source_mask_dir = source_root / "label_data"
    source_image_dir.mkdir(parents=True)
    source_mask_dir.mkdir(parents=True)
    static_dir.mkdir()
    (static_dir / "stover_review.html").write_text("<html>review</html>", encoding="utf-8")
    (static_dir / "stover_review.js").write_text("void 0;", encoding="utf-8")

    image = Image.new("RGB", (16, 12), (80, 120, 60))
    image.save(staging_root / "VOC2007" / "JPEGImages" / f"{image_id}.jpg")
    Image.fromarray(np.zeros((12, 16, 3), dtype=np.uint8), mode="RGB").save(
        staging_root / "VOC2007" / "SegmentationClass" / f"{image_id}.png"
    )
    image.save(source_image_dir / f"image_{stover_id}.jpg")
    source_mask_path = source_mask_dir / f"label_{stover_id}.png"
    Image.fromarray(np.zeros((12, 16), dtype=np.uint8), mode="L").save(source_mask_path)
    record = {
        "image_id": image_id,
        "stover_id": stover_id,
        "source_classes_present": [0],
        "eligible_for_training": False,
    }
    (staging_root / "integration_manifest.jsonl").write_text(
        json.dumps(record) + "\n", encoding="utf-8"
    )
    return (
        create_app(staging_root, source_root, static_dir),
        staging_root,
        source_mask_path,
    )


def test_review_page_serves_local_gallery_assets(tmp_path: Path) -> None:
    app, _, _ = _review_app(tmp_path)
    client = TestClient(app)

    assert client.get("/").status_code == 200
    assert client.get("/static/stover_review.js").status_code == 200
    response = client.get("/api/items")
    assert response.status_code == 200
    assert response.json()["counts"] == {
        "approved": 0,
        "rejected": 0,
        "pending": 1,
        "total": 1,
    }
    assert response.json()["items"][0]["status"] == "pending"


def test_review_decisions_persist_and_update_progress(tmp_path: Path) -> None:
    app, staging_root, _ = _review_app(tmp_path)
    client = TestClient(app)
    response = client.put("/api/items/500001", json={"status": "approved"})

    assert response.status_code == 200
    assert response.json()["counts"]["approved"] == 1
    manifest = json.loads(
        (staging_root / "review_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["items"]["500001"]["status"] == "approved"
    assert manifest["items"]["500001"]["updated_at"]

    refreshed_client = TestClient(create_app(
        staging_root,
        tmp_path / "source",
        tmp_path / "static",
    ))
    refreshed = refreshed_client.get("/api/items").json()
    assert refreshed["items"][0]["status"] == "approved"
    assert refreshed["counts"]["pending"] == 0


def test_mask_and_overlay_are_visualized_without_modifying_source_mask(
    tmp_path: Path,
) -> None:
    app, _, source_mask_path = _review_app(tmp_path)
    source_bytes = source_mask_path.read_bytes()
    client = TestClient(app)

    assert client.get("/api/items/500001/image").status_code == 200
    mask_response = client.get("/api/items/500001/mask")
    overlay_response = client.get("/api/items/500001/overlay")
    assert mask_response.status_code == 200
    assert mask_response.headers["content-type"] == "image/png"
    assert overlay_response.status_code == 200
    assert source_mask_path.read_bytes() == source_bytes


def test_unknown_candidates_and_statuses_are_rejected(tmp_path: Path) -> None:
    app, _, _ = _review_app(tmp_path)
    client = TestClient(app)

    assert client.put("/api/items/500999", json={"status": "approved"}).status_code == 404
    assert client.put("/api/items/500001", json={"status": "automatic"}).status_code == 422
