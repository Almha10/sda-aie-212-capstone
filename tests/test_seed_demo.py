from __future__ import annotations

import json
import shutil
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from app.db import get_inspection
from app.main import create_app
from src.detector import Detection
from src.seed_demo import seed_demo

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class FakeDetector:
    def __init__(self) -> None:
        self.calls = 0

    def save_annotated(
        self,
        image_path: Path,
        output_path: Path,
        confidence: float,
    ) -> list[Detection]:
        assert confidence == 0.4
        self.calls += 1
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        ImageDraw.Draw(image).rectangle((5, 5, 40, 40), outline="red", width=3)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        image.save(output_path, format="JPEG")
        if image_path.name.startswith("img-217_"):
            return []
        return [Detection(0, "pothole", 0.87, 5, 5, 40, 40)]


def test_seeded_demo_points_are_visible_repeatable_and_openable(tmp_path: Path) -> None:
    project_root = tmp_path / "project"
    (project_root / "data").mkdir(parents=True)
    (project_root / "results").mkdir()
    (project_root / "app" / "static").mkdir(parents=True)
    for relative in (
        "data/riyadh_region.geojson",
        "data/demo_points.json",
        "results/metrics.json",
        "app/static/index.html",
    ):
        source = PROJECT_ROOT / relative
        shutil.copy2(source, project_root / relative)
    shutil.copytree(
        PROJECT_ROOT / "data" / "demo_images",
        project_root / "data" / "demo_images",
    )
    database_path = project_root / "data" / "demo.sqlite3"
    detector = FakeDetector()

    assert seed_demo(project_root, database_path, detector) == 10
    assert seed_demo(project_root, database_path, detector) == 0
    assert detector.calls == 10
    before_refresh = get_inspection(database_path, "demo-img-179")
    assert before_refresh is not None
    assert seed_demo(project_root, database_path, detector, refresh=True) == 10
    assert detector.calls == 20
    after_refresh = get_inspection(database_path, "demo-img-179")
    assert after_refresh is not None
    assert after_refresh["created_at"] > before_refresh["created_at"]

    manifest = json.loads(
        (project_root / "data" / "demo_points.json").read_text(encoding="utf-8")
    )
    expected_ids = {point["id"] for point in manifest["points"]}
    app = create_app(
        project_root=project_root,
        database_path=database_path,
        detector=detector,
    )
    with TestClient(app) as client:
        page = client.get("/").text
        assert "الحمراء: صور متقاربة؛ الرقم عدد الصور" in page
        assert "الصفراء: صورة واحدة؛ الرقم عدد الحفر" in page
        response = client.get("/api/damages.geojson")
        assert response.status_code == 200
        features = response.json()["features"]
        assert {feature["properties"]["id"] for feature in features} == expected_ids - {
            "demo-img-217"
        }
        assert all(feature["properties"]["source"] == "demo" for feature in features)
        assert all(feature["properties"]["pothole_count"] > 0 for feature in features)
        assert all(
            feature["properties"]["location_label"] == "موقع تجريبي للعرض"
            for feature in features
        )
        assert get_inspection(database_path, "demo-img-217")["detections"] == []
        for feature in features:
            longitude, latitude = feature["geometry"]["coordinates"]
            point = next(
                item for item in manifest["points"] if item["id"] == feature["properties"]["id"]
            )
            assert [longitude, latitude] == [point["longitude"], point["latitude"]]
            image = client.get(
                f"/api/inspections/{feature['properties']['id']}/image",
                params={"type": "annotated"},
            )
            assert image.status_code == 200
            assert image.headers["content-type"].startswith("image/")
            assert image.content

        assert client.get("/api/inspections/demo-img-238/image?type=original").status_code == 200

    persisted_manifest = json.loads(
        (project_root / "data" / "demo_points.json").read_text(encoding="utf-8")
    )
    assert persisted_manifest == manifest
