# RoadGuard

## Project overview

RoadGuard detects potholes in road photographs and returns bounding boxes with confidence scores to help road-inspection teams review images. It analyzes the visible road damage; it does not determine where a pothole is located. The project follows the [SDA-AIE-212 project brief](https://github.com/snow10100/sda-aie-212/blob/main/Computer-Vision-Capstone.md); see also [project resources](RESOURCES.md) and the [optional AI prompt](RESOURCES.md#optional-prompt-for-an-ai-agent).

## Team

- Almha Alenzi — [@Almha10](https://github.com/Almha10)
- Sarah Albuqami — [@sarafaissal](https://github.com/sarafaissal)
- Amal Albsheer — [@amalalbsheer-wo](https://github.com/amalalbsheer-wo)
- Huda Ayoub — [@hhhaahh44-ship-it](https://github.com/hhhaahh44-ship-it)
- Haya Alhuwayshil — [@mhaya1893-sketch](https://github.com/mhaya1893-sketch)
  
## Presentation
The [project presentation (PDF, Arabic)](docs/RoadGuard.pdf) summarizes the problem, data, model, results, and demo.

## Example

The difficult reviewed example compares the original image with the model output. Green boxes are dataset labels; red boxes are model predictions.

| Input | Model prediction | What the answer means |
| --- | --- | --- |
| ![Original img-217](results/examples/difficult/img-217-before.jpg) | ![img-217 labels and predictions](results/examples/difficult/manual_06_img-217_jpg.rf.20e267cdb167c43140e67ec9f5328040.jpg) | The reviewer noted one pothole detected, soil at the road edge mistaken for another, and a shallow pothole missed because its color was close to the asphalt. |

![Image inspection](docs/screenshots/inspect.png)
*The inspection view accepts an image and presents its annotated result.*

## Dataset

- **Name and source** — The [Pothole dataset](https://universe.roboflow.com/brad-dwyer/pothole-voxrl), created by Atikur Rahman Chitholian. The local archive was named `Pothole.v1-raw.yolo26`; an upstream release ID and access date were not retained.
- **Why it fits** — It contains road images with one class, `pothole`, labeled with bounding boxes.
- **Size and splits** — 665 images: 465 train, 133 validation, and 67 test. The splits contain 1,256, 330, and 153 boxes respectively. The prepared split paths are in `data/potholes/data.yaml`.
- **Quality check** — The audit found no cross-split exact or near-duplicate images at the recorded pHash threshold. One zero-area box was excluded from the prepared copy; the source dataset was left unchanged. A separate visual review of 30 images flagged questionable annotations in `img-421` (partial box and a possible unboxed pothole), `img-654` (two boxes may cover one pothole), and `img-77` (a large box over the road edge and soil). These labels were not changed.
- **Usage terms** — Open Database License (ODbL) v1.0. Check the source terms before redistributing the dataset.
- **Limitations** — Every image has a pothole annotation, so the model was not tested on pothole-free roads. The source does not establish that the photographs are from Saudi Arabia or Riyadh.

Ten test-split images are copied into `data/demo_images` for the map demo. `data/demo_points.json` records their source, license, filenames, and presentation-only coordinates in Riyadh. Those coordinates are not the photographs' GPS locations.

## Model

- **Name and version** — Ultralytics YOLO26s, fine-tuned for the single `pothole` class. The trained checkpoint is `models/roadguard_best.pt`.
- **Why we chose it** — A compact object detector returns boxes and confidence scores suitable for image review. The pretrained COCO model has no pothole class, so it cannot answer the project question without fine-tuning. Performance on other road conditions and damage types is not established.
- **How we used it** — Training starts from the local `yolo26s.pt` checkpoint and writes the best model to `models/roadguard_best.pt`. Ultralytics is distributed under AGPL-3.0; check that license before redistributing or deploying the model.
- **Trade-off** — The dataset is small and has one class, and training was capped at half an hour. We gained a complete project evaluated on time, but gave up coverage of other damage types and potentially better accuracy on different roads.

## How to run the project

1. **Install.** Use Python 3.12. Create a virtual environment and install the inference requirements:

   ```bat
   py -3.12 -m venv venv
   venv\Scripts\python.exe -m pip install --upgrade pip
   venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

2. **Prepare files.** For inference and the website, provide `models/roadguard_best.pt` and `data/riyadh_region.geojson`. The training dataset and pretrained weights are not required to run the detector or website. For training, obtain the authorized dataset from the source above and the pretrained checkpoint from the [Ultralytics YOLO26 documentation](https://docs.ultralytics.com/models/yolo26/), place them at the paths used by `data/potholes/data.yaml` and `yolo26s.pt`, and leave the source dataset unchanged.

3. **Analyze an image.**

   ```bat
   venv\Scripts\python.exe predict.py path\to\image.jpg
   ```

   The command prints each detection's class, confidence, and pixel-coordinate box, then saves an annotated image under `outputs/`. Its default confidence comes from `results/metrics.json` (currently **0.40**), the same setting used by the website. Pass `--confidence 0.4` or another value to override it. A valid image with no detections prints `No potholes detected.` Missing or unreadable images produce an explicit error.

4. **Open the website.** Run `run.bat`; it starts the local API and opens the browser. The map uses MapLibre and OpenFreeMap tiles, so it needs an internet connection.

   ![Map](docs/screenshots/map.png)
   *The map view shows inspection locations.*

   ![Map list](docs/screenshots/map_list.png)
   *The list view shows the analyzed images and their pothole counts.*

5. **Run tests or train.** Install test dependencies and run the test suite:

   ```bat
   venv\Scripts\python.exe -m pip install -r requirements-test.txt
   venv\Scripts\python.exe -m pytest
   ```

   For a one-epoch path check on 100 training images, run `venv\Scripts\python.exe src\train.py --smoke`; for the configured full training run, use `venv\Scripts\python.exe src\train.py`. GPU training requires a CUDA 12.8-capable NVIDIA card and `requirements-train.txt`:

   ```bat
   venv\Scripts\python.exe -m pip install -r requirements-train.txt
   ```

## Technical notes

During inference, the detector decodes the image as BGR, resizes its long side to 640 pixels, and adds 16-pixel borders to form a 672-by-672 model input. Returned boxes are mapped back to the original image dimensions. The model returns pothole boxes and confidence scores; the application draws them on a copy of the input.

The selected confidence is read from `results/metrics.json`. The API validates submitted coordinates against the Riyadh boundary before mapping an inspection. Demo locations are marked as presentation-only, are excluded from live statistics, and are not represented as actual GPS data. Images with zero detections are not shown on the map.

## Evaluation

- **Examples checked** — The held-out test split contains **67 images and 153 ground-truth boxes**. It is separate from the 465 training images and was opened for evaluation once. Confidence was selected using the 133-image validation split before the test evaluation; `results/metrics.json` records that the test split was evaluated once.
- **Comparison** — The selected threshold is **0.40**. A predicted box counts as a match when its class agrees and its IoU with a ground-truth box is at least 0.5; each box can be matched once. The threshold was chosen to maximize box-level F1 on validation, with ties preferring precision and then the higher confidence.
- **Observed result** — The saved test metrics are:

  | Metric | Result |
  | --- | ---: |
  | Precision | 0.7066 |
  | Recall | 0.7712 |
  | F1 | 0.7375 |
  | mAP@50 | 0.7816 |
  | mAP@50:95 | 0.4769 |

  The confusion matrix has predicted classes as rows and ground-truth classes as columns:

  | Predicted \ Ground truth | pothole | background |
  | --- | ---: | ---: |
  | pothole | 118 | 49 |
  | background | 35 | 0 |

  The website and CLI were also checked on `img-105`: both used the metrics threshold of 0.40 and returned one pothole.

- **One case we examined** — The manual review covered 10 test images: four were marked correct, five had partial errors, and one was marked difficult. In `img-217`, the reviewer noted one pothole detected, soil at the road edge mistaken for another, and a shallow pothole missed because its color was close to the asphalt. The review and note are in `results/manual_check.csv`.

The initial single-image detector differed from saved evaluation box counts on **24 of 67 images**. Evaluation used `model.val` with `imgsz=640`, `rect=True`, batch 16, padding 0.5, NMS IoU 0.70, `max_det=300`, and confidence 0.001 before applying the fixed 0.40 threshold. Rectangular batches can therefore have 672-pixel dimensions. The detector now matches the saved counts for `img-238`, `img-410`, and `img-179`; overall count mismatches fell to **7 on CUDA and 8 on CPU**. The remaining cases use other batch-specific shapes (416-by-672 or 512-by-672), so they are not all identical to the fixed single-image canvas.

![Performance](docs/screenshots/performance.png)
*Evaluation metrics and confusion matrix.*

## What we would improve

We would add pothole-free road images and more road surfaces before making claims about false-positive behavior or performance on other conditions. We would also review the questionable labels with a second reviewer before changing them, and obtain geographically documented local data before making claims about Riyadh. The current compact, single-class model was feasible to train and evaluate locally, but the dataset is too limited to establish performance across broader road conditions or damage types.

---

Developed as part of **SDA-AIE-212 — Computer Vision Systems Development**  
[SDAIA Academy](https://github.com/SDAIAAcademy)
