from __future__ import annotations

import csv
import json
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from PIL import ExifTags, Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

from app import db
from app.geo import load_riyadh_region, point_is_in_riyadh
from src.detector import PotholeDetector

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
ALLOWED_IMAGE_FORMATS = {"JPEG": ".jpg", "PNG": ".png"}


def _coordinates_from_exif(image: Image.Image) -> tuple[float, float] | None:
    exif = image.getexif()
    gps_ifd_id = getattr(ExifTags.IFD, "GPSInfo", 34853)
    gps = exif.get_ifd(gps_ifd_id)
    if not gps:
        return None

    tags = {ExifTags.GPSTAGS.get(key, key): value for key, value in gps.items()}
    required = ("GPSLatitude", "GPSLatitudeRef", "GPSLongitude", "GPSLongitudeRef")
    if any(key not in tags for key in required):
        return None

    def degrees(values: Any) -> float:
        if len(values) != 3:
            raise ValueError("Invalid EXIF GPS coordinate.")
        return float(values[0]) + float(values[1]) / 60 + float(values[2]) / 3600

    try:
        latitude = degrees(tags["GPSLatitude"])
        longitude = degrees(tags["GPSLongitude"])
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    if str(tags["GPSLatitudeRef"]).upper() == "S":
        latitude = -latitude
    if str(tags["GPSLongitudeRef"]).upper() == "W":
        longitude = -longitude
    if not -90 <= latitude <= 90 or not -180 <= longitude <= 180:
        return None
    return latitude, longitude


def create_app(
    project_root: Path | None = None,
    database_path: Path | None = None,
    detector: Any | None = None,
) -> FastAPI:
    root = project_root or Path(__file__).resolve().parents[1]
    root = root.resolve()
    db_path = database_path or root / "data" / "roadguard.db"
    metrics_path = root / "results" / "metrics.json"
    boundary_path = root / "data" / "riyadh_region.geojson"
    static_path = root / "app" / "static" / "index.html"

    if not metrics_path.is_file():
        raise FileNotFoundError(f"Model metrics not found: {metrics_path}")
    if not boundary_path.is_file():
        raise FileNotFoundError(f"Riyadh boundary not found: {boundary_path}")
    if not static_path.is_file():
        raise FileNotFoundError(f"Web page not found: {static_path}")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    confidence = metrics.get("confidence_selection", {}).get("selected_threshold")
    if not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1:
        raise ValueError("results/metrics.json has no valid selected confidence threshold.")

    region_data, region = load_riyadh_region(boundary_path)
    db.initialize(db_path)

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        if application.state.detector is None:
            weights = root / "models" / "roadguard_best.pt"
            if not weights.is_file():
                raise FileNotFoundError(f"Trained model weights not found: {weights}")
            application.state.detector = PotholeDetector(weights=weights)
        yield

    app = FastAPI(title="RoadGuard", version="1.0", lifespan=lifespan)
    app.state.project_root = root
    app.state.database_path = db_path
    app.state.detector = detector
    app.state.metrics = metrics
    app.state.confidence = float(confidence)
    app.state.region = region
    app.state.region_data = region_data

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/", response_class=HTMLResponse)
    def index() -> FileResponse:
        return FileResponse(static_path, media_type="text/html; charset=utf-8")

    @app.get("/api/region.geojson")
    def get_region() -> dict[str, Any]:
        return app.state.region_data

    @app.post("/api/inspections")
    async def create_inspection(
        image: UploadFile = File(...),
        lat: float | None = Form(default=None),
        lon: float | None = Form(default=None),
        source: str = Form(default="auto"),
    ) -> dict[str, Any]:
        if source not in {"auto", "manual", "demo"}:
            raise HTTPException(status_code=422, detail="مصدر الموقع غير صالح.")
        if (lat is None) != (lon is None):
            raise HTTPException(status_code=422, detail="أرسل خط العرض وخط الطول معًا.")
        if source in {"manual", "demo"} and lat is None:
            raise HTTPException(status_code=422, detail="اختر نقطة على الخريطة أولًا.")
        if lat is not None and (not -90 <= lat <= 90 or not -180 <= lon <= 180):
            raise HTTPException(status_code=422, detail="إحداثيات الموقع غير صالحة.")

        content = await image.read(MAX_UPLOAD_BYTES + 1)
        if len(content) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="حجم الصورة يتجاوز 10 MB.")
        try:
            with Image.open(BytesIO(content)) as opened:
                image_format = opened.format
                opened.verify()
            with Image.open(BytesIO(content)) as opened:
                exif_location = _coordinates_from_exif(opened)
        except (UnidentifiedImageError, OSError, ValueError) as error:
            raise HTTPException(status_code=400, detail="الملف ليس صورة سليمة قابلة للقراءة.") from error
        if image_format not in ALLOWED_IMAGE_FORMATS:
            raise HTTPException(status_code=415, detail="الصيغ المقبولة هي JPG وPNG.")

        if source in {"manual", "demo"}:
            latitude, longitude = lat, lon
            location_source = source
        elif lat is not None:
            latitude, longitude = lat, lon
            location_source = "manual"
        elif exif_location is not None:
            latitude, longitude = exif_location
            location_source = "exif"
        else:
            latitude = longitude = None
            location_source = "none"

        within_region = (
            latitude is not None
            and longitude is not None
            and point_is_in_riyadh(app.state.region, longitude, latitude)
        )
        if source == "demo" and not within_region:
            raise HTTPException(status_code=400, detail="نقاط العرض التجريبي يجب أن تكون داخل منطقة الرياض.")
        if latitude is None:
            location_status = "no_location"
        elif within_region:
            location_status = "demo" if location_source == "demo" else "inside_riyadh"
        else:
            location_status = "outside_riyadh"

        inspection_id = uuid.uuid4().hex
        upload_dir = root / "data" / "inspections"
        upload_dir.mkdir(parents=True, exist_ok=True)
        suffix = ALLOWED_IMAGE_FORMATS[image_format]
        original_relative = Path("data") / "inspections" / f"{inspection_id}_original{suffix}"
        annotated_relative = Path("data") / "inspections" / f"{inspection_id}_annotated.jpg"
        original_path = root / original_relative
        annotated_path = root / annotated_relative
        original_path.write_bytes(content)
        detections = await run_in_threadpool(
            app.state.detector.save_annotated,
            original_path,
            annotated_path,
            app.state.confidence,
        )
        detection_records = [detection.__dict__ for detection in detections]
        record = {
            "id": inspection_id,
            "original_path": original_relative.as_posix(),
            "annotated_path": annotated_relative.as_posix(),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "detections": detection_records,
            "latitude": latitude,
            "longitude": longitude,
            "location_source": location_source,
            "location_status": location_status,
            "within_riyadh": bool(within_region),
        }
        try:
            db.insert_inspection(db_path, record)
        except OSError as error:
            db.delete_inspection(db_path, inspection_id)
            original_path.unlink(missing_ok=True)
            annotated_path.unlink(missing_ok=True)
            raise HTTPException(status_code=500, detail="تعذر حفظ نقطة العرض التجريبي.") from error

        if location_status == "no_location":
            message = "حُللت الصورة، لكن لا يوجد موقع GPS."
        elif location_status == "outside_riyadh":
            message = "حُللت الصورة، لكن الموقع خارج نطاق الرياض."
        elif location_source == "demo":
            message = "موقع تجريبي للعرض، وليس موقع الضرر الحقيقي."
        else:
            message = "تم تحليل الصورة وحفظ الفحص."
        return {
            "id": inspection_id,
            "created_at": record["created_at"],
            "detections": detection_records,
            "location_source": location_source,
            "location_status": location_status,
            "within_riyadh": bool(within_region),
            "message": message,
            "image_url": f"/api/inspections/{inspection_id}/image?type=annotated",
            "map_url": f"/api/damages.geojson#{inspection_id}" if within_region else None,
        }

    @app.get("/api/inspections")
    def list_inspections() -> list[dict[str, Any]]:
        return db.list_inspections(db_path)

    @app.get("/api/inspections/{inspection_id}/image")
    def get_inspection_image(inspection_id: str, type: str = "annotated") -> FileResponse:
        if type not in {"annotated", "original"}:
            raise HTTPException(status_code=422, detail="نوع الصورة يجب أن يكون original أو annotated.")
        inspection = db.get_inspection(db_path, inspection_id)
        if inspection is None:
            raise HTTPException(status_code=404, detail="الفحص غير موجود.")
        relative = inspection["annotated_path"] if type == "annotated" else inspection["original_path"]
        path = (root / relative).resolve()
        if root not in path.parents or not path.is_file():
            raise HTTPException(status_code=404, detail="صورة الفحص غير متاحة.")
        return FileResponse(path)

    @app.post("/api/inspections/{inspection_id}/demo-location")
    def set_demo_location(
        inspection_id: str,
        lat: float = Form(...),
        lon: float = Form(...),
    ) -> dict[str, str]:
        if not -90 <= lat <= 90 or not -180 <= lon <= 180:
            raise HTTPException(status_code=422, detail="إحداثيات الموقع غير صالحة.")
        if not point_is_in_riyadh(app.state.region, lon, lat):
            raise HTTPException(status_code=400, detail="اختر نقطة داخل منطقة الرياض.")
        if not db.set_demo_location(db_path, inspection_id, lat, lon):
            raise HTTPException(status_code=404, detail="الفحص غير موجود.")
        return {
            "id": inspection_id,
            "location_status": "demo",
            "message": "موقع تجريبي للعرض، وليس موقع الضرر الحقيقي.",
        }

    @app.get("/api/damages.geojson")
    def damages_geojson() -> dict[str, Any]:
        features = []
        for record in db.list_inspections(db_path):
            if (
                not record["within_riyadh"]
                or record["latitude"] is None
                or record["longitude"] is None
                or not record["detections"]
            ):
                continue
            features.append(
                {
                    "type": "Feature",
                    "id": record["id"],
                    "geometry": {
                        "type": "Point",
                        "coordinates": [record["longitude"], record["latitude"]],
                    },
                    "properties": {
                        "id": record["id"],
                        "pothole_count": len(record["detections"]),
                        "detections": record["detections"],
                        "created_at": record["created_at"],
                        "source": record["location_source"],
                        "location_source": record["location_source"],
                        "location_label": (
                            "موقع تجريبي للعرض"
                            if record["location_source"] == "demo"
                            else "موقع GPS من الصورة"
                            if record["location_source"] == "exif"
                            else "موقع محدد يدويًا"
                        ),
                    },
                }
            )
        return {"type": "FeatureCollection", "features": features}

    @app.get("/api/metrics")
    def get_metrics() -> dict[str, Any]:
        records = db.list_inspections(db_path)
        counted = [record for record in records if record["location_source"] != "demo"]
        payload = dict(app.state.metrics)
        payload["live_statistics"] = {
            "inspections": len(counted),
            "potholes_detected": sum(len(record["detections"]) for record in counted),
            "demo_points_excluded": sum(
                record["location_source"] == "demo" for record in records
            ),
        }
        return payload

    @app.get("/api/examples")
    def get_examples() -> dict[str, dict[str, str]]:
        selection_path = root / "results" / "examples" / "selection.json"
        if not selection_path.is_file():
            raise HTTPException(status_code=404, detail="أمثلة المراجعة غير متاحة.")
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
        review_notes = {}
        review_path = root / "results" / "manual_check.csv"
        if review_path.is_file():
            with review_path.open(encoding="utf-8-sig", newline="") as review_file:
                review_notes = {
                    row["image"]: row["review_note"]
                    for row in csv.DictReader(review_file)
                    if row.get("image") and row.get("review_note")
                }
        examples = {}
        for kind in ("correct", "incorrect", "difficult"):
            choices = selection.get(kind, [])
            if not choices:
                raise HTTPException(status_code=404, detail=f"لا يوجد مثال من النوع {kind}.")
            image_path = choices[0]["image"]
            examples[kind] = {
                "url": f"/api/examples/{kind}",
                "review_note": review_notes.get(image_path, ""),
            }
        return examples

    @app.get("/api/examples/{kind}")
    def get_example_image(kind: str) -> FileResponse:
        if kind not in {"correct", "incorrect", "difficult"}:
            raise HTTPException(status_code=404, detail="نوع المثال غير موجود.")
        selection_path = root / "results" / "examples" / "selection.json"
        if not selection_path.is_file():
            raise HTTPException(status_code=404, detail="أمثلة المراجعة غير متاحة.")
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
        choices = selection.get(kind, [])
        if not choices:
            raise HTTPException(status_code=404, detail="ملف المثال غير موجود.")
        path = (root / choices[0]["preview"]).resolve()
        expected_dir = (root / "results" / "examples" / kind).resolve()
        if expected_dir not in path.parents or not path.is_file():
            raise HTTPException(status_code=404, detail="ملف المثال غير متاح.")
        return FileResponse(path)

    return app


app = create_app()
