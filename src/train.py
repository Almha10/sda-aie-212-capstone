from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch
from ultralytics import YOLO
from ultralytics.data.utils import check_det_dataset

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def count_images(directory: Path) -> int:
    return sum(
        1
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune the local YOLO26s pothole model.")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run one epoch on exactly 100 training images.",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    data_yaml = project_root / "data" / "potholes" / "data.yaml"
    model_path = project_root / "yolo26s.pt"

    if not data_yaml.is_file():
        raise FileNotFoundError(f"Prepared dataset YAML not found: {data_yaml}")
    if not model_path.is_file():
        raise FileNotFoundError(f"Local pretrained weights not found: {model_path}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; refusing to train on CPU.")

    dataset = check_det_dataset(data_yaml, autodownload=False)
    train_images = Path(dataset["train"])
    valid_images = Path(dataset["val"])
    if not train_images.is_dir() or not valid_images.is_dir():
        raise FileNotFoundError("The training or validation image directory is missing.")

    training_image_count = count_images(train_images)
    if args.smoke and training_image_count < 100:
        raise ValueError(
            f"The smoke run requires 100 training images; found {training_image_count}."
        )

    settings = {
        "data": str(data_yaml),
        "device": 0,
        "imgsz": 640,
        "batch": 16,
        "amp": True,
        "workers": 4,
        "cache": False,
        "project": str(project_root / "runs" / "train"),
        "name": "smoke" if args.smoke else "roadguard",
        "exist_ok": False,
    }
    if args.smoke:
        settings.update(epochs=1, fraction=100)
    else:
        settings.update(epochs=100, time=0.5, patience=20)

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(
        f"Training images: {'100 (smoke)' if args.smoke else training_image_count}; "
        f"validation images: {count_images(valid_images)}"
    )

    model = YOLO(str(model_path))
    model.train(**settings)

    if args.smoke:
        print(f"Smoke run complete. Results: {model.trainer.save_dir}")
        return

    best_weights = Path(model.trainer.save_dir) / "weights" / "best.pt"
    if not best_weights.is_file():
        raise FileNotFoundError(f"Ultralytics did not produce best.pt: {best_weights}")
    destination = project_root / "models" / "roadguard_best.pt"
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_weights, destination)
    print(f"Best weights saved to: {destination}")


if __name__ == "__main__":
    main()
