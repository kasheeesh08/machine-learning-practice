# Object Detection with YOLO

This is an additional practice topic after Transfer Learning, not a topic from the original CampusX ZIP.

## Setup

From the repository root, activate your existing virtual environment and install:

```powershell
python -m pip install ultralytics opencv-python
```

The first run downloads the small `yolo11n.pt` pretrained weights. Exercises 1–3 download the sample `bus.jpg` automatically. An internet connection is needed for these downloads. Exercise 4 additionally requires a webcam and a desktop display.

## Exercises

1. `01_yolo_pretrained_inference.py` — run pretrained YOLO inference and inspect predicted classes and confidence scores.
2. `02_confidence_threshold_experiment.py` — compare detection counts at different confidence thresholds.
3. `03_inspect_bounding_boxes_and_iou.py` — inspect bounding-box coordinates and calculate intersection over union (IoU).
4. `04_webcam_object_detection.py` — optional live webcam detection; press `q` to quit.

Run from the repository root:

```powershell
python .\object-detection\exercises\01_yolo_pretrained_inference.py
```

Change the exercise filename to run the others. Model weights and generated `runs/` outputs should not be committed unless intentionally needed.

## Key concepts

- **Object detection:** predicts both object classes and their locations.
- **Bounding box:** rectangle represented here by `(x1, y1, x2, y2)` pixel coordinates.
- **Confidence:** model score associated with a predicted detection; increasing the threshold usually reduces detections.
- **IoU:** intersection area divided by union area; measures overlap between boxes.
- **Non-maximum suppression (NMS):** removes overlapping duplicate predictions based on their scores and an IoU threshold.
- **YOLO:** a family of one-stage object-detection models designed for efficient inference.

A confidence threshold is not the same as an IoU/NMS threshold: they control different parts of post-processing.
