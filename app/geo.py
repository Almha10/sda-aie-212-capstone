from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from shapely.geometry import Point, shape
from shapely.geometry.base import BaseGeometry


def load_riyadh_region(path: Path) -> tuple[dict[str, Any], BaseGeometry]:
    data = json.loads(path.read_text(encoding="utf-8"))
    features = [
        feature
        for feature in data.get("features", [])
        if feature.get("properties", {}).get("iso_3166_2") == "SA-01"
    ]
    if len(features) != 1:
        raise ValueError(f"Expected one SA-01 feature in {path}, found {len(features)}.")

    geometry = shape(features[0]["geometry"])
    if geometry.is_empty or not geometry.is_valid:
        raise ValueError(f"Riyadh boundary geometry is invalid: {path}")
    return data, geometry


def point_is_in_riyadh(region: BaseGeometry, longitude: float, latitude: float) -> bool:
    return region.covers(Point(longitude, latitude))
