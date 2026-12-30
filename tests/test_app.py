from __future__ import annotations

import csv
import io
import json
from threading import Lock
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from predict import build_parser
from app.main import MAX_UPLOAD_BYTES, create_app
from app.geo import load_riyadh_region, point_is_in_riyadh
from src.detector import (
    DEFAULT_CONFIDENCE,
    INFERENCE_MAX_DETECTIONS,
    INFERENCE_NMS_IOU,
    MODEL_INPUT_SIZE,
    Detection,
    PotholeDetector,
    draw_detection_annotations,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEMO_IMAGES = PROJECT_ROOT / "data" / "demo_images"
TEST_IMAGE = (
    PROJECT_ROOT
    / "data"
    / "demo_images"
    / "img-217_jpg.rf.20e267cdb167c43140e67ec9f5328040.jpg"
)
IMG_238 = (
    PROJECT_ROOT
    / "data"
    / "demo_images"
    / "img-238_jpg.rf.f146df7999e374dbeaba65f92c518159.jpg"
)
IMG_105 = (
    PROJECT_ROOT
    / "data"
    / "demo_images"
    / "img-105_jpg.rf.3fe9dff3d1631e79ecb480ff403bcb86.jpg"
)


class FakeDetector:
    def __init__(self) -> None:
        self.calls = 0

    def save_annotated(
        self,
        image_path: Path,
        output_path: Path,
        confidence: float,
    ) -> list[Detection]:
        self.calls += 1
        assert confidence == 0.4
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        draw = ImageDraw.Draw(image)
        detections = [
            Detection(0, "pothole", 0.91, 10, 10, 45, 45),
            Detection(0, "pothole", 0.83, 55, 55, 90, 90),
        ]
        for detection in detections:
            draw.rectangle(
                (detection.x1, detection.y1, detection.x2, detection.y2),
                outline="red",
                width=3,
            )
        image.save(output_path, format="JPEG")
        return detections


def build_client(tmp_path: Path) -> TestClient:
    app = create_app(
        project_root=PROJECT_ROOT,
        database_path=tmp_path / "roadguard-test.sqlite3",
        detector=FakeDetector(),
    )
    return TestClient(app)


def jpeg_bytes() -> bytes:
    image = Image.new("RGB", (120, 80), "gray")
    output = io.BytesIO()
    image.save(output, format="JPEG")
    return output.getvalue()


def post_image(
    client: TestClient,
    *,
    source: str = "auto",
    latitude: float | None = None,
    longitude: float | None = None,
    filename: str = "road.jpg",
    content: bytes | None = None,
) -> Any:
    data: dict[str, str] = {"source": source}
    if latitude is not None:
        data["lat"] = str(latitude)
    if longitude is not None:
        data["lon"] = str(longitude)
    return client.post(
        "/api/inspections",
        data=data,
        files={"image": (filename, content or jpeg_bytes(), "image/jpeg")},
    )


def test_cpu_detector_loads_and_returns_pothole_class() -> None:
    assert TEST_IMAGE.is_file()
    detector = PotholeDetector(
        weights=PROJECT_ROOT / "models" / "roadguard_best.pt",
        device="cpu",
    )
    detections = detector.predict(TEST_IMAGE, confidence=0.4)
    assert detector.device == "cpu"
    assert detections
    assert {detection.class_name for detection in detections} == {"pothole"}


def test_confidence_labels_render_white_text_on_red_boxes() -> None:
    image = Image.new("RGB", (240, 160), "black")
    detections = [
        Detection(0, "pothole", 0.87, 28, 35, 122, 108),
        Detection(0, "pothole", 0.63, 34, 38, 128, 112),
    ]
    annotated = draw_detection_annotations(image, detections)
    colors = annotated.getcolors(maxcolors=annotated.width * annotated.height)
    assert colors is not None
    counts = {color: count for count, color in colors}
    assert counts.get((217, 45, 32), 0) > 0
    assert counts.get((255, 255, 255), 0) > 0
    assert annotated.size == image.size


def test_detector_uses_evaluation_inference_settings() -> None:
    class RecordingModel:
        def __init__(self) -> None:
            self.arguments: dict[str, Any] = {}

        def predict(self, **arguments: Any) -> list[SimpleNamespace]:
            self.arguments = arguments
            return [SimpleNamespace(boxes=None)]

    detector = object.__new__(PotholeDetector)
    detector.device = "cpu"
    detector._inference_lock = Lock()
    detector.model = RecordingModel()

    assert detector.predict(TEST_IMAGE) == []
    assert detector.model.arguments["conf"] == DEFAULT_CONFIDENCE == 0.4
    assert detector.model.arguments["imgsz"] == MODEL_INPUT_SIZE == 672
    assert detector.model.arguments["iou"] == INFERENCE_NMS_IOU == 0.7
    assert detector.model.arguments["max_det"] == INFERENCE_MAX_DETECTIONS == 300
    assert detector.model.arguments["rect"] is False
    assert detector.model.arguments["device"] == "cpu"
    assert detector.model.arguments["source"].shape == (672, 672, 3)


def test_detector_counts_match_saved_evaluation_predictions() -> None:
    detector = PotholeDetector(
        weights=PROJECT_ROOT / "models" / "roadguard_best.pt",
        device="cpu",
    )
    saved_predictions = PROJECT_ROOT / "results" / "test_evaluation" / "labels"

    for image_id in ("img-238", "img-410", "img-179"):
        image = next(
            DEMO_IMAGES.glob(f"{image_id}_*.jpg")
        )
        prediction_file = saved_predictions / f"{image.stem}.txt"
        expected_count = sum(
            float(line.split()[-1]) >= DEFAULT_CONFIDENCE
            for line in prediction_file.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()
        )
        assert len(detector.predict(image, confidence=DEFAULT_CONFIDENCE)) == expected_count


def test_cli_default_matches_site_for_img105(tmp_path: Path) -> None:
    parser = build_parser(PROJECT_ROOT)
    cli_args = parser.parse_args([str(IMG_105)])
    detector = PotholeDetector(
        weights=PROJECT_ROOT / "models" / "roadguard_best.pt",
        device="cpu",
    )
    cli_detections = detector.save_annotated(
        IMG_105,
        tmp_path / "img-105-cli-annotated.jpg",
        cli_args.confidence,
    )
    database_path = tmp_path / "roadguard-img105.sqlite3"
    app = create_app(
        project_root=PROJECT_ROOT,
        database_path=database_path,
        detector=detector,
    )
    inspection_id = None
    try:
        with TestClient(app) as client:
            response = post_image(
                client,
                filename=IMG_105.name,
                content=IMG_105.read_bytes(),
            )
            assert response.status_code == 200
            result = response.json()
            inspection_id = result["id"]
            assert cli_args.confidence == client.app.state.confidence == 0.4
            assert len(cli_detections) == len(result["detections"]) == 1
    finally:
        if inspection_id:
            upload_dir = PROJECT_ROOT / "data" / "inspections"
            for suffix in ("_original.jpg", "_annotated.jpg"):
                (upload_dir / f"{inspection_id}{suffix}").unlink(missing_ok=True)


def test_all_prepared_yolo_labels_are_valid_and_inside_images() -> None:
    dataset_root = PROJECT_ROOT / "data" / "potholes"
    if not dataset_root.is_dir():
        pytest.skip(
            "Prepared dataset data/potholes is not available; skipping YOLO label validation."
        )

    for split in ("train", "valid", "test"):
        image_dir = dataset_root / split / "images"
        label_dir = dataset_root / split / "labels"
        images = {
            image.stem: image
            for image in image_dir.iterdir()
            if image.is_file()
        }
        assert images
        label_paths = list(label_dir.glob("*.txt"))
        assert {label.stem for label in label_paths} == set(images)
        for label_path in label_paths:
            assert label_path.stem in images
            with Image.open(images[label_path.stem]) as image:
                image.verify()
            for line_number, line in enumerate(
                label_path.read_text(encoding="utf-8-sig").splitlines(),
                1,
            ):
                if not line.strip():
                    continue
                fields = line.split()
                assert len(fields) == 5, f"{label_path}:{line_number}"
                class_id, center_x, center_y, width, height = map(float, fields)
                assert class_id == 0, f"{label_path}:{line_number}"
                assert width > 0 and height > 0, f"{label_path}:{line_number}"
                assert 0 <= center_x - width / 2 <= center_x + width / 2 <= 1
                assert 0 <= center_y - height / 2 <= center_y + height / 2 <= 1


def test_riyadh_polygon_accepts_riyadh_and_rejects_jeddah_and_buraidah() -> None:
    _, region = load_riyadh_region(PROJECT_ROOT / "data" / "riyadh_region.geojson")
    assert point_is_in_riyadh(region, 46.6753, 24.7136)
    assert not point_is_in_riyadh(region, 39.19, 21.5)
    assert not point_is_in_riyadh(region, 43.96, 26.33)


def test_valid_upload_and_non_image_rejection(tmp_path: Path) -> None:
    with build_client(tmp_path) as client:
        response = post_image(client)
        assert response.status_code == 200
        result = response.json()
        assert result["location_status"] == "no_location"
        assert len(result["detections"]) == 2
        assert result["image_url"].endswith("?type=annotated")

        invalid = post_image(client, content=b"not an image")
        assert invalid.status_code == 400


def test_image_size_limit_and_content_detection(tmp_path: Path) -> None:
    with build_client(tmp_path) as client:
        too_large = post_image(client, content=b"x" * (MAX_UPLOAD_BYTES + 1))
        assert too_large.status_code == 413

        png = io.BytesIO()
        Image.new("RGB", (20, 20), "white").save(png, format="PNG")
        mislabeled_extension = post_image(
            client,
            filename="not-really-jpg.jpg",
            content=png.getvalue(),
        )
        assert mislabeled_extension.status_code == 200


def test_manual_point_and_two_boxes_make_one_geojson_feature(tmp_path: Path) -> None:
    with build_client(tmp_path) as client:
        response = post_image(
            client,
            source="manual",
            latitude=24.7136,
            longitude=46.6753,
        )
        assert response.status_code == 200
        feature_collection = client.get("/api/damages.geojson").json()
        assert len(feature_collection["features"]) == 1
        feature = feature_collection["features"][0]
        assert feature["properties"]["pothole_count"] == 2
        assert feature["geometry"]["coordinates"] == [46.6753, 24.7136]

        image_response = client.get(
            f"/api/inspections/{feature['properties']['id']}/image",
            params={"type": "annotated"},
        )
        inspection = client.get("/api/inspections").json()[0]
        annotated_path = PROJECT_ROOT / inspection["annotated_path"]
        assert image_response.status_code == 200
        assert image_response.content == annotated_path.read_bytes()


def test_demo_point_is_visible_but_excluded_from_live_statistics(tmp_path: Path) -> None:
    with build_client(tmp_path) as client:
        response = post_image(
            client,
            source="demo",
            latitude=24.7136,
            longitude=46.6753,
        )
        assert response.status_code == 200
        assert response.json()["location_status"] == "demo"
        assert response.json()["message"] == "موقع تجريبي للعرض، وليس موقع الضرر الحقيقي."
        assert "موقع تجريبي للعرض" in client.get("/").text

        geojson = client.get("/api/damages.geojson").json()
        assert len(geojson["features"]) == 1
        assert geojson["features"][0]["properties"]["source"] == "demo"
        stats = client.get("/api/metrics").json()["live_statistics"]
        assert stats == {
            "inspections": 0,
            "potholes_detected": 0,
            "demo_points_excluded": 1,
        }
        assert geojson["features"][0]["properties"]["location_label"] == "موقع تجريبي للعرض"


def test_no_gps_not_mapped_and_outside_manual_point_is_not_mapped(tmp_path: Path) -> None:
    with build_client(tmp_path) as client:
        no_gps = post_image(client)
        outside = post_image(
            client,
            source="manual",
            latitude=26.33,
            longitude=43.96,
        )
        assert no_gps.status_code == 200
        assert outside.status_code == 200
        assert outside.json()["location_status"] == "outside_riyadh"
        assert client.get("/api/damages.geojson").json()["features"] == []


def test_demo_location_outside_riyadh_is_rejected(tmp_path: Path) -> None:
    with build_client(tmp_path) as client:
        response = post_image(
            client,
            source="demo",
            latitude=26.33,
            longitude=43.96,
        )
        assert response.status_code == 400
        assert client.get("/api/inspections").json() == []


def test_performance_metrics_and_all_example_urls_match_the_page(tmp_path: Path) -> None:
    with build_client(tmp_path) as client:
        metrics = client.get("/api/metrics")
        assert metrics.status_code == 200
        metric_data = metrics.json()
        assert {"test_split", "test_metrics", "confidence_selection"} <= metric_data.keys()
        assert metric_data["test_split"]["images"] == 67
        assert metric_data["test_split"]["ground_truth_boxes"] == 153
        assert metric_data["test_metrics"]["confusion_matrix"][0][0] == 118

        examples = client.get("/api/examples")
        assert examples.status_code == 200
        assert set(examples.json()) == {"correct", "incorrect", "difficult"}
        selection_path = PROJECT_ROOT / "results" / "examples" / "selection.json"
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
        with (PROJECT_ROOT / "results" / "manual_check.csv").open(
            encoding="utf-8-sig",
            newline="",
        ) as review_file:
            notes = {
                row["image"]: row["review_note"]
                for row in csv.DictReader(review_file)
                if row.get("image")
            }
        for kind, example in examples.json().items():
            assert example["url"].startswith("/")
            assert "\\" not in example["url"]
            assert example["review_note"] == notes[selection[kind][0]["image"]]
            image = client.get(example["url"])
            assert image.status_code == 200
            assert image.headers["content-type"].startswith("image/")
            assert image.content


def test_assigning_demo_location_does_not_run_detection_again(tmp_path: Path) -> None:
    client = build_client(tmp_path)
    detector = client.app.state.detector
    with client:
        uploaded = post_image(client)
        inspection_id = uploaded.json()["id"]
        outside = client.post(
            f"/api/inspections/{inspection_id}/demo-location",
            data={"lat": "26.33", "lon": "43.96"},
        )
        assert outside.status_code == 400
        response = client.post(
            f"/api/inspections/{inspection_id}/demo-location",
            data={"lat": "24.7136", "lon": "46.6753"},
        )
        assert response.status_code == 200
        assert detector.calls == 1
        feature = client.get("/api/damages.geojson").json()["features"][0]
        assert feature["properties"]["id"] == inspection_id
        assert feature["properties"]["source"] == "demo"
        assert feature["properties"]["pothole_count"] == 2


def test_img238_cpu_analysis_location_and_map_persist_after_restart(tmp_path: Path) -> None:
    assert IMG_238.is_file()
    database_path = tmp_path / "roadguard-img238.sqlite3"
    detector = PotholeDetector(
        weights=PROJECT_ROOT / "models" / "roadguard_best.pt",
        device="cpu",
    )
    app = create_app(
        project_root=PROJECT_ROOT,
        database_path=database_path,
        detector=detector,
    )
    inspection_id = None
    try:
        with TestClient(app) as client:
            uploaded = post_image(
                client,
                filename=IMG_238.name,
                content=IMG_238.read_bytes(),
            )
            assert uploaded.status_code == 200
            result = uploaded.json()
            inspection_id = result["id"]
            assert result["detections"]

            assigned = client.post(
                f"/api/inspections/{inspection_id}/demo-location",
                data={"lon": "46.6753", "lat": "24.7136"},
            )
            assert assigned.status_code == 200
            features = client.get("/api/damages.geojson").json()["features"]
            feature = next(item for item in features if item["properties"]["id"] == inspection_id)
            assert feature["properties"]["source"] == "demo"
            assert feature["geometry"]["coordinates"] == [46.6753, 24.7136]

        restarted_app = create_app(
            project_root=PROJECT_ROOT,
            database_path=database_path,
            detector=FakeDetector(),
        )
        with TestClient(restarted_app) as client:
            features = client.get("/api/damages.geojson").json()["features"]
            assert any(item["properties"]["id"] == inspection_id for item in features)
    finally:
        if inspection_id:
            upload_dir = PROJECT_ROOT / "data" / "inspections"
            for suffix in ("_original.jpg", "_annotated.jpg"):
                (upload_dir / f"{inspection_id}{suffix}").unlink(missing_ok=True)
