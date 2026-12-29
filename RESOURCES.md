# Finding a dataset and a vision model

Start with one picture. **What should the computer tell you about it?** Choose the closest question below. The examples are starting points. Your group chooses the problem.

[Examples](#examples) · [Datasets](#data-sources) · [Models](#model-choices) · [Curation](#curation) · [Annotation](#annotation) · [First prediction](#first-prediction) · [Evaluation](#evaluation) · [Deployment](#local-deployment) · [Optional AI prompt](#optional-prompt-for-an-ai-agent)

## Examples

| Question | Real images and labels | Model to investigate | First check |
| --- | --- | --- | --- |
| Which dish is in this photo? | [Food-101](https://huggingface.co/datasets/ethz/food101) has a dish name for each image. | [nateraw/food](https://huggingface.co/nateraw/food) predicts food categories. | Is the dish on the model’s label list? Compare the top prediction with the known label. |
| Where are the bicycles in this street scene? | [COCO](https://huggingface.co/datasets/detection-datasets/coco) includes labeled boxes. | [DETR ResNet-50](https://huggingface.co/facebook/detr-resnet-50) predicts boxes, labels and scores. | Check which bicycles the model missed and whether it counted one twice. Include an image with no bicycles. |
| Can a click outline a pet in a photo? | [Oxford-IIIT Pet](https://www.tensorflow.org/datasets/catalog/oxford_iiit_pet) includes pet, background and boundary labels. | [SAM 2](https://github.com/facebookresearch/sam2) can propose a mask from a click. | Click inside the pet and compare the outline with the labeled region. Decide how to treat the boundary. Record the click so you can repeat the check. |

A **mask** tells you which pixels belong to a region. In the pet example, the click is part of the input. If your project needs to find every pet automatically, choose a model that can locate pets on its own.

## Data sources

Search for the object **and** the kind of label you need. For example, try “date fruit variety classification”, “date fruit bounding boxes” or “date fruit instance masks”. Each search describes a different task.

| Where to look | What to inspect |
| --- | --- |
| [Hugging Face image datasets](https://huggingface.co/datasets?modality=modality:image) | Open the viewer and inspect the actual image and label columns. Read the dataset card for the source and splits. |
| [Roboflow Universe](https://universe.roboflow.com/) | Check boxes or masks on several images. Look for missing objects, overlapping boxes and the available export formats. |
| [Kaggle Datasets](https://www.kaggle.com/datasets) | Read the file list, original source and usage terms. Check whether labels are included. |
| [COCO downloads](https://cocodataset.org/#download) | Check the category names and choose an image set with matching annotations. |

## Model choices

| Need | Where to start | What to verify |
| --- | --- | --- |
| One label for the whole image | [Image classifiers](https://huggingface.co/models?pipeline_tag=image-classification) or [TorchVision](https://docs.pytorch.org/vision/stable/models.html) | Read the class list and the resize, crop and color settings for the exact weights. |
| A box around each object | [YOLO26](https://docs.ultralytics.com/models/yolo26/) or [DETR](https://huggingface.co/docs/transformers/en/model_doc/detr) | Check that the model recognizes the target. Confirm how its boxes map back to the original picture. |
| A category for each pixel | [SegFormer](https://huggingface.co/docs/transformers/en/model_doc/segformer) | Check the checkpoint’s categories and resize its output to the original image. |
| A separate outline per object | [Mask R-CNN](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.maskrcnn_resnet50_fpn.html) or [Ultralytics segmentation](https://docs.ultralytics.com/tasks/segment/) | Check that two touching objects receive separate masks. |

A **checkpoint** is a saved version of a trained model. Two checkpoints with the same architecture may recognize different classes. On Hugging Face, look at the model card and **Files and versions**. On TorchVision, use the image transforms listed with the chosen weights. Record the source, exact version, usage terms and how to obtain the files.

## Curation

**Can these images answer your question?** Before a large download, check the original source, usage terms, sample images and labels. Record the dataset version and any access restrictions.

1. **Inspect a sample.** Look at ordinary cases, difficult cases and images without the target. Compare camera angles, lighting and object sizes with what you expect.
2. **Check files and labels.** Count examples per class. Flag unreadable images, missing labels, duplicates and conflicting labels. A missing annotation file may mean the image was never reviewed.
3. **Keep originals intact.** Record which examples you excluded or corrected and why. Save a file list so the same selection can be used again.
4. **Reserve evaluation images.** Use official splits where appropriate. Keep near-duplicates, frames from the same scene and copies of one image together. Apply training variations after splitting. If using a ready-made model, keep evaluation examples separate from any settings you adjust.

A useful audit can be a short note in the README covering what you inspected, a problem you found, what you changed and one remaining limitation.

## Annotation

**What should two people label the same way?** Decide whether the task needs one label per image, a box around each object, a count or an outline. If the existing labels fit, check a few and use them.

For a tray of dates, a possible rule is “Draw one box around each distinguishable date. Box only the visible part. Flag uncertain cases for review.” A verified empty tray has zero objects. One box around the entire tray would teach a different task.

- **Try a few images first.** Include touching objects, partially hidden objects and empty scenes. Compare two independent judgments where possible. Resolve disagreement before labeling more.
- **Choose a tool.** [CVAT](https://docs.cvat.ai/docs/annotation/manual-annotation/shapes/shape-mode-basics/) supports drawing shapes. [Label Studio](https://labelstud.io/templates/) offers templates. [SAM 2](https://github.com/facebookresearch/sam2) can suggest outlines. Review suggestions for missed objects, merged objects and wrong boundaries.
- **Check the export.** Open the exported labels on the original images. Confirm class names and positions. [YOLO detection labels](https://docs.ultralytics.com/datasets/detect/) use normalized center coordinates, width and height. [COCO detection boxes](https://cocodataset.org/#format-data) use a top-left corner, width and height in pixels.
- **Keep the rule.** Record any corrections and how you treated unclear examples. [CVAT quality control](https://docs.cvat.ai/docs/qa-analytics/quality-control/) offers additional checks.

## First prediction

Try one example before processing a collection. Use the exact checkpoint’s image processor or documented transforms. Check color order, image size, scaling and label names. Keep the original image alongside the prediction.

- **Classification.** Map the top score to the checkpoint’s label list.
- **Detection.** Draw the returned boxes on the original image. Check whether the library already restored the coordinates.
- **Segmentation.** Place the mask over the original image and check its edges.

If a box is shifted, check resizing and padding. If the correct label is missing from the model’s vocabulary, choose different weights or consider fine-tuning. If a model needs a click or a box, include that prompt in the example.

Useful references include [Transformers pipelines](https://huggingface.co/docs/transformers/en/pipeline_tutorial) and [Ultralytics Predict](https://docs.ultralytics.com/modes/predict/).

## Evaluation

**How would you know the prediction was useful?** Choose a simple check before looking at the reserved examples. Compare against the reference labels. Report how many examples you checked.

| Task | A sufficient first check |
| --- | --- |
| Classification | Count correct labels out of all images checked. Look for a class the model often confuses. |
| Detection | Match each predicted box to at most one reference of the same class using a stated overlap rule. Use each reference once. Count matches, false alarms and misses. |
| Counting | Take the absolute difference between predicted and actual counts per image, then average those differences. Inspect one image for missed or duplicated objects. |
| Segmentation | For a nonempty target, divide the area common to both masks by the area covered by either. Explain how boundaries and empty masks were handled. |

Keep one small table of actual observations. Add rows as needed.

| Example | Expected answer | Model answer | What happened? |
| --- | --- | --- | --- |
| [File name] | [Reference] | [Observed prediction] | [Correct, missed, extra or uncertain] |

Explain one difficult case. If the original model’s training images are unknown, state that limitation. A few examples demonstrate the evaluation process. They cannot establish performance in every setting.

See [classification metrics](https://scikit-learn.org/stable/modules/model_evaluation.html#classification-metrics) and [detection metrics](https://docs.ultralytics.com/guides/yolo-performance-metrics/) for more detail.

## Local deployment

**Can someone try a new image without retraining?** A local program or a notebook that loads saved weights and accepts a new image is enough.

1. List the required software, packages and model download steps. Include any expected folder locations.
2. Give an exact command or notebook sequence. Point out where to choose a new input and where the result appears.
3. Start a fresh session and follow those steps. Check a known example, then a different input. If the output changes unexpectedly, compare preprocessing and class names first.
4. Explain how the program handles an unreadable file. A valid image with no objects is a different outcome.

Document the steps you actually tested. Mark anything you could not verify as pending. No website, hosted service or model conversion is required.

## Optional extensions

Only use this section if the group requests an extension. These additions carry no extra marks.

| Request | A small first step |
| --- | --- |
| Web page or app | Connect one image picker to the existing prediction function. Show the same result as the local version. |
| API | Use [FastAPI file uploads](https://fastapi.tiangolo.com/tutorial/request-files/) to accept one image and return an understandable answer. |
| Run on a different device | Check [ONNX Runtime](https://onnxruntime.ai/docs/get-started/with-python.html) or [browser inference](https://onnxruntime.ai/docs/get-started/with-javascript/web.html). Compare a known input before and after conversion. |

Keep the local version working. Confirm permission before uploading files or publishing a service.

## Optional prompt for an AI agent

```text
Read AGENTS.md and README.md. Use the relevant sections of RESOURCES.md. We want to solve [problem].
Our input is [example] and the answer we need is [output].
We can run the project on [device, or say "unsure"].

Find up to two realistic dataset and model pairs. Check the actual labels
and model outputs. Link the sources, explain any access limits and suggest
the smallest useful test. Tell us what you could verify and ask which
option we prefer before downloading large files or training anything.
```
