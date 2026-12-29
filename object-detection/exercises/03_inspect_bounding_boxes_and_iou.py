"""Inspect predicted boxes and calculate IoU for two example boxes."""
from pathlib import Path
from urllib.request import urlretrieve
from ultralytics import YOLO


def iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0

print("Example IoU:", round(iou((10, 10, 50, 50), (30, 30, 70, 70)), 3))
IMAGE = Path(__file__).resolve().parent / "bus.jpg"
if not IMAGE.exists():
    urlretrieve("https://ultralytics.com/images/bus.jpg", IMAGE)
model = YOLO("yolo11n.pt")
result = model.predict(source=str(IMAGE), conf=0.25, verbose=False)[0]
for box in result.boxes:
    coords = [round(float(v), 1) for v in box.xyxy[0]]
    label = result.names[int(box.cls[0])]
    print(f"{label}: box={coords}, confidence={float(box.conf[0]):.3f}")
