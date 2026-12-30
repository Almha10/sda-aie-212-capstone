from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw
from ultralytics import YOLO

from src.detector import (
    INFERENCE_IMAGE_SIZE,
    INFERENCE_MAX_DETECTIONS,
    INFERENCE_NMS_IOU,
    Detection,
    draw_detection_annotations,
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
CONFIDENCE_THRESHOLDS = tuple(round(value / 100, 2) for value in range(5, 100, 5))
IOU_THRESHOLD = 0.5


def list_images(directory: Path) -> list[Path]:
    return sorted(
        path
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def read_ground_truth(image_path: Path, label_path: Path) -> list[tuple[int, tuple[float, ...]]]:
    if not label_path.is_file():
        raise FileNotFoundError(f"Missing label file for {image_path}: {label_path}")
    with Image.open(image_path) as image:
        width, height = image.size

    boxes = []
    for line_number, line in enumerate(label_path.read_text(encoding="utf-8-sig").splitlines(), 1):
        values = line.split()
        if not values:
            continue
        if len(values) != 5:
            raise ValueError(f"Invalid YOLO label at {label_path}:{line_number}")
        class_id, center_x, center_y, box_width, box_height = map(float, values)
        boxes.append(
            (
                int(class_id),
                (
                    (center_x - box_width / 2) * width,
                    (center_y - box_height / 2) * height,
                    (center_x + box_width / 2) * width,
                    (center_y + box_height / 2) * height,
                ),
            )
        )
    return boxes


def box_iou(first: tuple[float, ...], second: tuple[float, ...]) -> float:
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[2], second[2])
    bottom = min(first[3], second[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union else 0.0


def match_boxes(
    ground_truth: list[tuple[int, tuple[float, ...]]],
    predictions: list[dict[str, Any]],
    confidence: float,
) -> tuple[int, int, int, list[float]]:
    eligible = [prediction for prediction in predictions if prediction["confidence"] >= confidence]
    candidates = []
    for gt_index, (gt_class, gt_box) in enumerate(ground_truth):
        for pred_index, prediction in enumerate(eligible):
            if gt_class == prediction["class_id"]:
                overlap = box_iou(gt_box, prediction["box"])
                if overlap >= IOU_THRESHOLD:
                    candidates.append((overlap, gt_index, pred_index))
    candidates.sort(reverse=True)

    matched_gt: set[int] = set()
    matched_predictions: set[int] = set()
    matched_ious = []
    for overlap, gt_index, pred_index in candidates:
        if gt_index not in matched_gt and pred_index not in matched_predictions:
            matched_gt.add(gt_index)
            matched_predictions.add(pred_index)
            matched_ious.append(overlap)

    true_positives = len(matched_gt)
    false_positives = len(eligible) - len(matched_predictions)
    false_negatives = len(ground_truth) - true_positives
    return true_positives, false_positives, false_negatives, matched_ious


def collect_predictions(model: YOLO, images: list[Path], device: int | str) -> dict[Path, list[dict[str, Any]]]:
    predictions: dict[Path, list[dict[str, Any]]] = {}
    for result in model.predict(
        source=[str(path) for path in images],
        conf=min(CONFIDENCE_THRESHOLDS),
        imgsz=INFERENCE_IMAGE_SIZE,
        iou=INFERENCE_NMS_IOU,
        max_det=INFERENCE_MAX_DETECTIONS,
        rect=True,
        device=device,
        stream=True,
        verbose=False,
        save=False,
    ):
        image_path = Path(result.path).resolve()
        detections = []
        if result.boxes is not None:
            boxes = result.boxes
            for coordinates, confidence, class_id in zip(
                boxes.xyxy.cpu().tolist(),
                boxes.conf.cpu().tolist(),
                boxes.cls.cpu().tolist(),
            ):
                detections.append(
                    {
                        "box": tuple(float(value) for value in coordinates),
                        "confidence": float(confidence),
                        "class_id": int(class_id),
                    }
                )
        predictions[image_path] = detections
    return predictions


def choose_confidence(
    images: list[Path],
    labels_dir: Path,
    predictions: dict[Path, list[dict[str, Any]]],
) -> tuple[float, dict[str, float | int]]:
    ground_truth = {
        image.resolve(): read_ground_truth(image, labels_dir / f"{image.stem}.txt")
        for image in images
    }
    if not images:
        raise ValueError("Validation split contains no images.")

    best_threshold = CONFIDENCE_THRESHOLDS[0]
    best_metrics: dict[str, float | int] | None = None
    best_key = (-1.0, -1.0, -1.0)
    for threshold in CONFIDENCE_THRESHOLDS:
        tp = fp = fn = 0
        for image in images:
            image_tp, image_fp, image_fn, _ = match_boxes(
                ground_truth[image.resolve()],
                predictions.get(image.resolve(), []),
                threshold,
            )
            tp += image_tp
            fp += image_fp
            fn += image_fn
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        metrics: dict[str, float | int] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
        }
        key = (f1, precision, threshold)
        if key > best_key:
            best_key = key
            best_threshold = threshold
            best_metrics = metrics

    if best_metrics is None:
        raise RuntimeError("Could not select a confidence threshold from validation data.")
    return best_threshold, best_metrics


def read_saved_predictions(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    predictions = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        values = line.split()
        if len(values) != 6:
            raise ValueError(f"Expected YOLO box and confidence at {path}:{line_number}")
        class_id, center_x, center_y, width, height, confidence = map(float, values)
        predictions.append(
            {
                "class_id": int(class_id),
                "confidence": confidence,
                "normalized_box": (center_x, center_y, width, height),
            }
        )
    return predictions


def pixel_predictions(
    image_path: Path,
    saved_predictions_dir: Path,
) -> list[dict[str, Any]]:
    with Image.open(image_path) as image:
        image_width, image_height = image.size
    predictions = []
    for prediction in read_saved_predictions(saved_predictions_dir / f"{image_path.stem}.txt"):
        center_x, center_y, width, height = prediction["normalized_box"]
        predictions.append(
            {
                "class_id": prediction["class_id"],
                "confidence": prediction["confidence"],
                "box": (
                    (center_x - width / 2) * image_width,
                    (center_y - height / 2) * image_height,
                    (center_x + width / 2) * image_width,
                    (center_y + height / 2) * image_height,
                ),
            }
        )
    return predictions


def save_confusion_matrix(
    matrix: list[list[int]],
    class_names: list[str],
    output_path: Path,
) -> None:
    labels = class_names + ["background"]
    cell_size = 120
    margin = 180
    image = Image.new("RGB", (margin + cell_size * len(labels), margin + cell_size * len(labels)), "white")
    draw = ImageDraw.Draw(image)
    draw.text((10, 10), "Confusion matrix: rows=predicted, columns=ground truth", fill="black")
    maximum = max((value for row in matrix for value in row), default=0) or 1
    for row, row_values in enumerate(matrix):
        draw.text((10, margin + row * cell_size + cell_size // 2), labels[row], fill="black")
        for column, value in enumerate(row_values):
            x1 = margin + column * cell_size
            y1 = margin + row * cell_size
            shade = int(255 - 140 * value / maximum)
            draw.rectangle(
                (x1, y1, x1 + cell_size, y1 + cell_size),
                fill=(shade, 255, shade),
                outline="black",
                width=1,
            )
            draw.text((x1 + cell_size // 2 - 8, y1 + cell_size // 2 - 8), str(value), fill="black")
    for column, label in enumerate(labels):
        draw.text((margin + column * cell_size + 8, margin - 24), label, fill="black")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)


def create_review_artifacts(
    test_images: list[Path],
    labels_dir: Path,
    saved_predictions_dir: Path,
    examples_dir: Path,
    manual_csv: Path,
    confidence: float,
) -> None:
    selected = random.Random(212).sample(test_images, min(10, len(test_images)))
    examples_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, image_path in enumerate(selected, 1):
        ground_truth = read_ground_truth(image_path, labels_dir / f"{image_path.stem}.txt")
        with Image.open(image_path) as image:
            annotated = image.convert("RGB")
        draw = ImageDraw.Draw(annotated)
        predictions = [
            prediction
            for prediction in pixel_predictions(image_path, saved_predictions_dir)
            if prediction["confidence"] >= confidence
        ]
        width, height = annotated.size

        for _, box in ground_truth:
            draw.rectangle(box, outline="lime", width=max(2, width // 400))

        prediction_detections = [
            Detection(
                class_id=prediction["class_id"],
                class_name="pothole",
                confidence=prediction["confidence"],
                x1=prediction["box"][0],
                y1=prediction["box"][1],
                x2=prediction["box"][2],
                y2=prediction["box"][3],
            )
            for prediction in predictions
        ]
        annotated = draw_detection_annotations(annotated, prediction_detections)

        tp, fp, fn, overlaps = match_boxes(ground_truth, predictions, confidence)
        preview_path = examples_dir / f"manual_{index:02d}_{image_path.stem}.jpg"
        annotated.save(preview_path, quality=92)
        rows.append(
            {
                "image": str(image_path),
                "expected_boxes": len(ground_truth),
                "predicted_boxes": len(predictions),
                "matched_ious_at_0.5": ";".join(f"{value:.4f}" for value in overlaps),
                "confidence_threshold": confidence,
                "automatic_counts_at_iou_0.5": f"TP={tp};FP={fp};FN={fn}",
                "review_result": "pending_visual_review",
                "review_note": "",
                "preview": str(preview_path),
            }
        )

    manual_csv.parent.mkdir(parents=True, exist_ok=True)
    with manual_csv.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]) if rows else [
            "image", "expected_boxes", "predicted_boxes", "matched_ious_at_0.5",
            "automatic_counts_at_iou_0.5", "review_result", "review_note", "preview",
        ])
        writer.writeheader()
        writer.writerows(rows)


def finalize_manual_examples(project_root: Path) -> None:
    results_dir = project_root / "results"
    manual_csv = results_dir / "manual_check.csv"
    if not manual_csv.is_file():
        raise FileNotFoundError(f"Manual review file not found: {manual_csv}")

    with manual_csv.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    required = {"correct": 3, "incorrect": 2, "difficult": 1}
    for result, required_count in required.items():
        selected = [row for row in rows if row.get("review_result", "").strip().lower() == result]
        if len(selected) < required_count:
            raise ValueError(
                f"Manual review needs {required_count} '{result}' examples; found {len(selected)}."
            )
        if result == "difficult" and not selected[0].get("review_note", "").strip():
            raise ValueError("Add a short explanation in review_note for the difficult example.")

    examples_dir = results_dir / "examples"
    manifest: dict[str, list[dict[str, str]]] = {}
    for result, required_count in required.items():
        selected = [row for row in rows if row.get("review_result", "").strip().lower() == result]
        destination_dir = examples_dir / result
        destination_dir.mkdir(parents=True, exist_ok=True)
        manifest[result] = []
        for row in selected[:required_count]:
            preview = Path(row["preview"])
            if not preview.is_absolute():
                preview = project_root / preview
            if not preview.is_file():
                raise FileNotFoundError(f"Reviewed preview image not found: {preview}")
            destination = destination_dir / preview.name
            shutil.copy2(preview, destination)
            manifest[result].append(
                {
                    "image": row["image"],
                    "preview": destination.relative_to(project_root).as_posix(),
                    "review_note": row.get("review_note", "").strip(),
                }
            )

    manifest_path = examples_dir / "selection.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved three correct, two incorrect, and one difficult reviewed example under {examples_dir}.")
    print(f"Selection record: {manifest_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Select confidence on validation, then evaluate test once.")
    parser.add_argument(
        "--weights",
        type=Path,
        default=Path("models/roadguard_best.pt"),
        help="Trained weights (default: models/roadguard_best.pt).",
    )
    parser.add_argument(
        "--finalize-manual-review",
        action="store_true",
        help="Create the six final examples from completed manual_check.csv without model inference.",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    if args.finalize_manual_review:
        finalize_manual_examples(project_root)
        return

    weights = args.weights if args.weights.is_absolute() else project_root / args.weights
    data_yaml = project_root / "data" / "potholes" / "data.yaml"
    if not weights.is_file():
        raise FileNotFoundError(f"Trained weights not found: {weights}")
    if not data_yaml.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {data_yaml}")

    import torch

    device: int | str = 0 if torch.cuda.is_available() else "cpu"
    dataset_root = data_yaml.parent
    valid_images = list_images(dataset_root / "valid" / "images")
    test_images = list_images(dataset_root / "test" / "images")
    if not valid_images:
        raise ValueError("Validation split contains no images.")
    if not test_images:
        raise ValueError("Test split contains no images.")
    results_dir = project_root / "results"
    test_lock = results_dir / "test_evaluation_started.json"
    if test_lock.exists():
        raise RuntimeError(
            f"The test split has already been opened by this script: {test_lock}. "
            "Refusing to evaluate it a second time."
        )

    model = YOLO(str(weights))
    valid_predictions = collect_predictions(model, valid_images, device)
    confidence, validation_metrics = choose_confidence(
        valid_images,
        dataset_root / "valid" / "labels",
        valid_predictions,
    )

    results_dir.mkdir(parents=True, exist_ok=True)
    with test_lock.open("x", encoding="utf-8") as file:
        json.dump(
            {
                "started_at_utc": datetime.now(timezone.utc).isoformat(),
                "weights": str(weights),
                "confidence_selected_on_valid": confidence,
            },
            file,
            indent=2,
        )
        file.write("\n")

    evaluation_dir = project_root / "results" / "test_evaluation"
    test_metrics = model.val(
        data=str(data_yaml),
        split="test",
        imgsz=INFERENCE_IMAGE_SIZE,
        batch=16,
        device=device,
        workers=4,
        conf=0.001,
        iou=INFERENCE_NMS_IOU,
        max_det=INFERENCE_MAX_DETECTIONS,
        rect=True,
        plots=False,
        save_txt=True,
        save_conf=True,
        project=str(evaluation_dir.parent),
        name=evaluation_dir.name,
        exist_ok=False,
    )
    class_count = len(test_metrics.names)
    if class_count != 1:
        raise ValueError("This project evaluation currently expects exactly one class.")
    test_labels_dir = dataset_root / "test" / "labels"
    saved_predictions_dir = Path(test_metrics.save_dir) / "labels"
    true_positives = false_positives = false_negatives = 0
    for image_path in test_images:
        ground_truth = read_ground_truth(image_path, test_labels_dir / f"{image_path.stem}.txt")
        predictions = pixel_predictions(image_path, saved_predictions_dir)
        image_tp, image_fp, image_fn, _ = match_boxes(ground_truth, predictions, confidence)
        true_positives += image_tp
        false_positives += image_fp
        false_negatives += image_fn
    matrix = [
        [true_positives, false_positives],
        [false_negatives, 0],
    ]
    precision = true_positives / (true_positives + false_positives) if true_positives + false_positives else 0.0
    recall = true_positives / (true_positives + false_negatives) if true_positives + false_negatives else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    test_box_count = sum(
        1
        for label in test_labels_dir.glob("*.txt")
        for line in label.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    )
    report = {
        "weights": str(weights),
        "dataset": str(data_yaml),
        "test_split": {
            "images": len(test_images),
            "ground_truth_boxes": test_box_count,
            "evaluated_once": True,
        },
        "confidence_selection": {
            "split": "valid",
            "method": "maximize box-level F1 at IoU >= 0.5; ties prefer precision then higher confidence",
            "threshold_candidates": list(CONFIDENCE_THRESHOLDS),
            "selected_threshold": confidence,
            "validation_metrics": validation_metrics,
            "validation_images": len(valid_images),
        },
        "test_metrics": {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "map50": float(test_metrics.box.map50),
            "map50_95": float(test_metrics.box.map),
            "confusion_matrix": matrix,
            "confusion_matrix_labels": list(test_metrics.names.values()) + ["background"],
            "confusion_matrix_rows": "predicted class",
            "confusion_matrix_columns": "ground-truth class",
        },
        "test_evaluation_dir": str(test_metrics.save_dir),
        "manual_review": {
            "csv": str(project_root / "results" / "manual_check.csv"),
            "status": "pending_visual_review",
            "seed": 212,
            "images": min(10, len(test_images)),
        },
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    save_confusion_matrix(
        matrix,
        list(test_metrics.names.values()),
        Path(test_metrics.save_dir) / "confusion_matrix.png",
    )
    create_review_artifacts(
        test_images,
        test_labels_dir,
        Path(test_metrics.save_dir) / "labels",
        results_dir / "examples",
        results_dir / "manual_check.csv",
        confidence,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("Manual review is pending. Inspect results/manual_check.csv and its preview images.")


if __name__ == "__main__":
    main()
