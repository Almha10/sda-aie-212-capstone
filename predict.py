from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.detector import PotholeDetector


def load_default_confidence(project_root: Path) -> float:
    metrics_path = project_root / "results" / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    confidence = metrics.get("confidence_selection", {}).get("selected_threshold")
    if (
        isinstance(confidence, bool)
        or not isinstance(confidence, (int, float))
        or not 0 <= confidence <= 1
    ):
        raise ValueError("results/metrics.json has no valid selected confidence threshold.")
    return float(confidence)


def build_parser(project_root: Path) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Detect potholes in one image.")
    parser.add_argument("image", type=Path, help="Path to an input image.")
    default_confidence = load_default_confidence(project_root)
    parser.add_argument(
        "--confidence",
        type=float,
        default=default_confidence,
        help=f"Minimum detection confidence (default: {default_confidence:.2f}).",
    )
    return parser


def main() -> None:
    project_root = Path(__file__).resolve().parent
    args = build_parser(project_root).parse_args()
    output_path = project_root / "outputs" / f"{args.image.stem}_pred.jpg"
    detector = PotholeDetector()
    detections = detector.save_annotated(args.image, output_path, args.confidence)

    if not detections:
        print("No potholes detected.")
    else:
        for detection in detections:
            print(
                f"{detection.class_name}: confidence={detection.confidence:.3f}, "
                f"box=({detection.x1:.1f}, {detection.y1:.1f}, "
                f"{detection.x2:.1f}, {detection.y2:.1f})"
            )
    print(f"Annotated image: {output_path}")


if __name__ == "__main__":
    main()
