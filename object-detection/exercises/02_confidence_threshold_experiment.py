"""Compare how confidence thresholds affect YOLO detections."""
from pathlib import Path
from urllib.request import urlretrieve
from ultralytics import YOLO

IMAGE = Path(__file__).resolve().parent / "bus.jpg"
if not IMAGE.exists():
    urlretrieve("https://ultralytics.com/images/bus.jpg", IMAGE)
model = YOLO("yolo11n.pt")
for threshold in (0.10, 0.25, 0.50, 0.75):
    results = model.predict(source=str(IMAGE), conf=threshold, save=False, verbose=False)
    print(f"confidence={threshold:.2f}: {len(results[0].boxes)} detections")
