from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Sequence

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

INFERENCE_IMAGE_SIZE = 640
# Keep the half-stride padding used by rectangular validation batches.
INFERENCE_PADDING = 16
MODEL_INPUT_SIZE = INFERENCE_IMAGE_SIZE + INFERENCE_PADDING * 2
INFERENCE_NMS_IOU = 0.7
INFERENCE_MAX_DETECTIONS = 300
DEFAULT_CONFIDENCE = 0.4


@dataclass(frozen=True)
class Detection:
    class_id: int
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float


def _confidence_font(size: int) -> ImageFont.ImageFont:
    windows_fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    for font_path in (
        windows_fonts / "arial.ttf",
        windows_fonts / "segoeui.ttf",
        Path("DejaVuSans.ttf"),
    ):
        try:
            return ImageFont.truetype(str(font_path), size=size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def draw_detection_annotations(
    image: Image.Image,
    detections: Sequence[Detection],
) -> Image.Image:
    annotated = image.convert("RGB")
    draw = ImageDraw.Draw(annotated)
    image_width, image_height = annotated.size
    short_side = min(image_width, image_height)
    font_size = max(10, min(32, round(short_side * 0.035)))
    box_width = max(2, round(font_size / 8))
    padding = max(2, round(font_size / 6))
    font = _confidence_font(font_size)
    label_rectangles: list[tuple[int, int, int, int]] = []
    red = (217, 45, 32)

    boxes = []
    for detection in detections:
        left = max(0, min(image_width - 1, round(detection.x1)))
        top = max(0, min(image_height - 1, round(detection.y1)))
        right = max(left, min(image_width - 1, round(detection.x2)))
        bottom = max(top, min(image_height - 1, round(detection.y2)))
        boxes.append((detection, left, top, right, bottom))
        draw.rectangle((left, top, right, bottom), outline=red, width=box_width)

    for detection, left, top, right, bottom in boxes:
        text = f"{max(0.0, min(1.0, detection.confidence)):.0%}"
        selected_font = font
        text_bounds = draw.textbbox((0, 0), text, font=selected_font)
        text_width = text_bounds[2] - text_bounds[0]
        text_height = text_bounds[3] - text_bounds[1]
        label_width = text_width + padding * 2
        label_height = text_height + padding * 2
        while (label_width > image_width or label_height > image_height) and font_size > 6:
            font_size -= 1
            selected_font = _confidence_font(font_size)
            text_bounds = draw.textbbox((0, 0), text, font=selected_font)
            text_width = text_bounds[2] - text_bounds[0]
            text_height = text_bounds[3] - text_bounds[1]
            label_width = text_width + padding * 2
            label_height = text_height + padding * 2
        label_width = min(label_width, image_width)
        label_height = min(label_height, image_height)
        max_left = image_width - label_width
        max_top = image_height - label_height
        x_positions = [left, left - label_width, right - label_width, 0, max_left]
        x_positions.extend(range(0, max_left + 1, max(1, label_width + padding)))
        x_positions = list(dict.fromkeys(max(0, min(max_left, x)) for x in x_positions))
        y_positions = [top - label_height, top, bottom, bottom - label_height]
        step = label_height + padding
        for offset in range(step, image_height + step, step):
            y_positions.extend((bottom + offset, top - label_height - offset))
        y_positions.extend(range(0, max_top + 1, max(1, step)))
        y_positions = list(dict.fromkeys(max(0, min(max_top, y)) for y in y_positions))

        chosen = None
        least_overlap = None
        for label_top in y_positions:
            for label_left in x_positions:
                rectangle = (
                    label_left,
                    label_top,
                    label_left + label_width,
                    label_top + label_height,
                )
                overlaps = [
                    max(0, min(rectangle[2], existing[2]) - max(rectangle[0], existing[0]))
                    * max(0, min(rectangle[3], existing[3]) - max(rectangle[1], existing[1]))
                    for existing in label_rectangles
                ]
                score = sum(overlaps)
                if score == 0:
                    chosen = rectangle
                    break
                if least_overlap is None or score < least_overlap[0]:
                    least_overlap = (score, rectangle)
            if chosen is not None:
                break
        if chosen is None:
            if least_overlap is None:
                raise RuntimeError("Could not place a confidence label inside the image.")
            chosen = least_overlap[1]
        label_rectangles.append(chosen)
        draw.rectangle(
            (chosen[0], chosen[1], chosen[2] - 1, chosen[3] - 1),
            fill=red,
        )
        draw.text(
            (chosen[0] + padding - text_bounds[0], chosen[1] + padding - text_bounds[1]),
            text,
            font=selected_font,
            fill=(255, 255, 255),
        )
    return annotated


class PotholeDetector:
    def __init__(
        self,
        weights: str | Path | None = None,
        device: int | str | None = None,
    ) -> None:
        project_root = Path(__file__).resolve().parents[1]
        self.weights = Path(weights) if weights else project_root / "models" / "roadguard_best.pt"
        if not self.weights.is_absolute():
            self.weights = (project_root / self.weights).resolve()
        if not self.weights.is_file():
            raise FileNotFoundError(f"Trained model weights not found: {self.weights}")

        self.device = device if device is not None else (0 if torch.cuda.is_available() else "cpu")
        self.model = YOLO(str(self.weights))
        self._inference_lock = Lock()

    def predict(
        self,
        image_path: str | Path,
        confidence: float = DEFAULT_CONFIDENCE,
    ) -> list[Detection]:
        image = Path(image_path)
        if not image.is_file():
            raise FileNotFoundError(f"Image not found: {image}")
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1")

        source = cv2.imread(str(image), cv2.IMREAD_COLOR)
        if source is None:
            raise OSError(f"Could not decode image: {image}")
        source_height, source_width = source.shape[:2]
        scale = INFERENCE_IMAGE_SIZE / max(source_height, source_width)
        resized_width = max(1, min(round(source_width * scale), INFERENCE_IMAGE_SIZE))
        resized_height = max(1, min(round(source_height * scale), INFERENCE_IMAGE_SIZE))
        if (resized_width, resized_height) != (source_width, source_height):
            source = cv2.resize(
                source,
                (resized_width, resized_height),
                interpolation=cv2.INTER_LINEAR,
            )
        pad_left = (MODEL_INPUT_SIZE - resized_width) // 2
        pad_top = (MODEL_INPUT_SIZE - resized_height) // 2
        model_input = np.full(
            (MODEL_INPUT_SIZE, MODEL_INPUT_SIZE, 3),
            114,
            dtype=np.uint8,
        )
        model_input[
            pad_top : pad_top + resized_height,
            pad_left : pad_left + resized_width,
        ] = source

        with self._inference_lock:
            results = self.model.predict(
                source=model_input,
                conf=confidence,
                imgsz=MODEL_INPUT_SIZE,
                iou=INFERENCE_NMS_IOU,
                max_det=INFERENCE_MAX_DETECTIONS,
                rect=False,
                device=self.device,
                verbose=False,
                save=False,
            )
        if not results:
            return []

        result = results[0]
        if result.boxes is None:
            return []

        x_scale = resized_width / source_width
        y_scale = resized_height / source_height
        detections: list[Detection] = []
        for box in result.boxes:
            class_id = int(box.cls.item())
            x1, y1, x2, y2 = (
                float(value)
                for value in box.xyxy[0].tolist()
            )
            detections.append(
                Detection(
                    class_id=class_id,
                    class_name=str(result.names[class_id]),
                    confidence=float(box.conf.item()),
                    x1=max(0.0, min(source_width - 1, (x1 - pad_left) / x_scale)),
                    y1=max(0.0, min(source_height - 1, (y1 - pad_top) / y_scale)),
                    x2=max(0.0, min(source_width - 1, (x2 - pad_left) / x_scale)),
                    y2=max(0.0, min(source_height - 1, (y2 - pad_top) / y_scale)),
                )
            )
        return detections

    def save_annotated(
        self,
        image_path: str | Path,
        output_path: str | Path,
        confidence: float = DEFAULT_CONFIDENCE,
    ) -> list[Detection]:
        image = Path(image_path)
        if not image.is_file():
            raise FileNotFoundError(f"Image not found: {image}")
        detections = self.predict(image, confidence)

        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(image) as source:
            annotated = draw_detection_annotations(source, detections)
        if destination.suffix.lower() in {".jpg", ".jpeg"}:
            annotated.save(destination, quality=95)
        else:
            annotated.save(destination)
        return detections
