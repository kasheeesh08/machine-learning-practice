# Image Segmentation

Additional practice after Object Detection. These exercises use the pretrained Ultralytics YOLO11n segmentation model (`yolo11n-seg.pt`) and a sample image.

## Setup

Activate your project virtual environment, then install:

```powershell
python -m pip install ultralytics opencv-python matplotlib numpy
```

The first run downloads the pretrained segmentation weights. Exercises 1–3 download the Ultralytics `bus.jpg` sample if it is not already in the current working directory. Internet access is required for these downloads. Exercise 4 requires a working webcam and desktop display; press Q to quit.

## Exercises

1. `01_pretrained_yolo_segmentation.py` — run instance segmentation and save an annotated image.
2. `02_inspect_masks_and_pixels.py` — inspect mask dimensions and approximate pixel areas.
3. `03_semantic_vs_instance_segmentation.py` — visualize separate instance masks and a combined class-ID map. The latter is a teaching approximation built from instance masks, not a semantic segmentation model.
4. `04_webcam_segmentation.py` — run real-time instance segmentation from a webcam.

Run from the repository root:

```powershell
python .\image-segmentation\exercises\01_pretrained_yolo_segmentation.py
```

Replace the exercise filename to run the others.

## Concepts

- **Semantic segmentation:** assigns a class label to each pixel; objects of the same class are not necessarily separated as individual instances.
- **Instance segmentation:** detects individual objects and predicts a pixel mask for each instance.
- **Mask:** a pixel-level representation of an object's region.
- **Confidence threshold:** filters predictions below a selected confidence score.
- **Intersection over Union (IoU):** measures overlap between predicted and reference regions or boxes.

## Practical note

The pretrained model is trained on common object categories. It will not reliably segment arbitrary custom objects without suitable training or fine-tuning.
