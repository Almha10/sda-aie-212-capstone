from __future__ import annotations

import argparse
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app import db
from app.geo import load_riyadh_region, point_is_in_riyadh
from src.detector import PotholeDetector


def _read_manifest(path: Path) -> list[dict[str, Any]]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    dataset = manifest.get("dataset", {})
    required_citation = ("name", "creator", "source_url", "license")
    if any(not dataset.get(field) for field in required_citation):
        raise ValueError(f"Demo image source and license are incomplete: {path}")
    points = manifest.get("points")
    if not isinstance(points, list) or not points:
        raise ValueError(f"Demo point manifest must contain images: {path}")

    identifiers: set[str] = set()
    filenames: set[str] = set()
    for point in points:
        identifier = point.get("id")
        filename = point.get("image")
        if not isinstance(identifier, str) or not identifier:
            raise ValueError("Each demo point needs a non-empty id.")
        if not isinstance(filename, str) or Path(filename).name != filename:
            raise ValueError(f"Invalid demo image filename for {identifier}.")
        if identifier in identifiers or filename in filenames:
            raise ValueError("Demo point ids and image filenames must be unique.")
        if point.get("split") != "test" or point.get("source") != "demo":
            raise ValueError(f"{identifier} must be a demo point from the test split.")
        if point.get("label") != "موقع تجريبي للعرض":
            raise ValueError(f"{identifier} must be labeled as a demo location.")
        for coordinate in ("latitude", "longitude"):
            value = point.get(coordinate)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{identifier} has an invalid {coordinate}.")
        identifiers.add(identifier)
        filenames.add(filename)
    return points


def seed_demo(
    project_root: Path | None = None,
    database_path: Path | None = None,
    detector: Any | None = None,
    refresh: bool = False,
) -> int:
    root = (project_root or Path(__file__).resolve().parents[1]).resolve()
    db_path = database_path or root / "data" / "roadguard.db"
    manifest_path = root / "data" / "demo_points.json"
    image_dir = root / "data" / "demo_images"
    metrics_path = root / "results" / "metrics.json"
    boundary_path = root / "data" / "riyadh_region.geojson"

    points = _read_manifest(manifest_path)
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    confidence = metrics.get("confidence_selection", {}).get("selected_threshold")
    if (
        isinstance(confidence, bool)
        or not isinstance(confidence, (int, float))
        or not 0 <= confidence <= 1
    ):
        raise ValueError("results/metrics.json has no valid selected confidence threshold.")
    _, region = load_riyadh_region(boundary_path)
    db.initialize(db_path)

    existing = {record["id"]: record for record in db.list_inspections(db_path)}
    for point in points:
        record = existing.get(point["id"])
        if record and record["location_source"] != "demo":
            raise ValueError(f"Demo id {point['id']} conflicts with a non-demo inspection.")

    pending = points if refresh else [point for point in points if point["id"] not in existing]
    if not pending:
        print(f"Demo map already seeded: {len(points)} images.")
        return 0

    active_detector = detector or PotholeDetector(weights=root / "models" / "roadguard_best.pt")
    processed = 0
    for point in pending:
        latitude = float(point["latitude"])
        longitude = float(point["longitude"])
        if not point_is_in_riyadh(region, longitude, latitude):
            raise ValueError(f"Demo location {point['id']} is outside Riyadh.")

        original_relative = Path("data") / "demo_images" / point["image"]
        original_path = (image_dir / point["image"]).resolve()
        if (
            root not in original_path.parents
            or image_dir.resolve() not in original_path.parents
            or not original_path.is_file()
        ):
            raise FileNotFoundError(f"Demo image not found: {original_path}")

        annotated_relative = Path("data") / "inspections" / f"{point['id']}_annotated.jpg"
        annotated_path = root / annotated_relative
        detections = active_detector.save_annotated(
            original_path,
            annotated_path,
            float(confidence),
        )

        record = {
            "id": point["id"],
            "original_path": original_relative.as_posix(),
            "annotated_path": annotated_relative.as_posix(),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "detections": [detection.__dict__ for detection in detections],
            "latitude": latitude,
            "longitude": longitude,
            "location_source": "demo",
            "location_status": "demo",
            "within_riyadh": True,
        }
        try:
            if point["id"] in existing:
                if not db.update_inspection_detections(
                    db_path,
                    point["id"],
                    record["detections"],
                    record["created_at"],
                ):
                    raise RuntimeError(f"Demo inspection disappeared during refresh: {point['id']}")
            else:
                db.insert_inspection(db_path, record)
        except sqlite3.Error:
            annotated_path.unlink(missing_ok=True)
            raise
        processed += 1
        verb = "Refreshed" if point["id"] in existing else "Seeded"
        print(f"{verb} {point['id']}: {len(detections)} detected potholes.")

    action = "Refreshed" if refresh else "Seeded"
    print(f"{action} {processed} demo map images.")
    return processed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Seed or refresh analyzed demo map points.")
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Run inference again for existing demo points and replace their detections.",
    )
    seed_demo(refresh=parser.parse_args().refresh)
