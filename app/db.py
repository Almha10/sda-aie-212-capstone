from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator


@contextmanager
def database(path: Path) -> Iterator[sqlite3.Connection]:
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def initialize(path: Path) -> None:
    with database(path) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS inspections (
                id TEXT PRIMARY KEY,
                original_path TEXT NOT NULL,
                annotated_path TEXT NOT NULL,
                created_at TEXT NOT NULL,
                detections_json TEXT NOT NULL,
                latitude REAL,
                longitude REAL,
                location_source TEXT NOT NULL,
                location_status TEXT NOT NULL,
                within_riyadh INTEGER NOT NULL
            )
            """
        )


def insert_inspection(path: Path, record: dict[str, Any]) -> None:
    with database(path) as connection:
        connection.execute(
            """
            INSERT INTO inspections (
                id, original_path, annotated_path, created_at, detections_json,
                latitude, longitude, location_source, location_status, within_riyadh
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record["id"],
                record["original_path"],
                record["annotated_path"],
                record["created_at"],
                json.dumps(record["detections"], ensure_ascii=False),
                record["latitude"],
                record["longitude"],
                record["location_source"],
                record["location_status"],
                int(record["within_riyadh"]),
            ),
        )


def update_inspection_detections(
    path: Path,
    inspection_id: str,
    detections: list[dict[str, Any]],
    created_at: str,
) -> bool:
    with database(path) as connection:
        cursor = connection.execute(
            """
            UPDATE inspections
            SET detections_json = ?, created_at = ?
            WHERE id = ?
            """,
            (json.dumps(detections, ensure_ascii=False), created_at, inspection_id),
        )
    return cursor.rowcount == 1


def get_inspection(path: Path, inspection_id: str) -> dict[str, Any] | None:
    with database(path) as connection:
        row = connection.execute(
            "SELECT * FROM inspections WHERE id = ?",
            (inspection_id,),
        ).fetchone()
    return _row_to_dict(row) if row else None


def list_inspections(path: Path) -> list[dict[str, Any]]:
    with database(path) as connection:
        rows = connection.execute(
            "SELECT * FROM inspections ORDER BY created_at DESC, id DESC"
        ).fetchall()
    return [_row_to_dict(row) for row in rows]


def delete_inspection(path: Path, inspection_id: str) -> None:
    with database(path) as connection:
        connection.execute("DELETE FROM inspections WHERE id = ?", (inspection_id,))


def set_demo_location(
    path: Path,
    inspection_id: str,
    latitude: float,
    longitude: float,
) -> bool:
    with database(path) as connection:
        cursor = connection.execute(
            """
            UPDATE inspections
            SET latitude = ?, longitude = ?, location_source = 'demo',
                location_status = 'demo', within_riyadh = 1
            WHERE id = ?
            """,
            (latitude, longitude, inspection_id),
        )
    return cursor.rowcount == 1


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    result = dict(row)
    result["detections"] = json.loads(result.pop("detections_json"))
    result["within_riyadh"] = bool(result["within_riyadh"])
    return result
