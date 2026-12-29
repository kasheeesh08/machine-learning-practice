"""Run pretrained YOLO instance segmentation on a sample image."""
from pathlib import Path
from urllib.request import urlretrieve
from ultralytics import YOLO

IMAGE = Path("bus.jpg")
if not IMAGE.exists():
    urlretrieve("https://ultralytics.com/images/bus.jpg", IMAGE)

model = YOLO("yolo11n-seg.pt")
results = model.predict(source=str(IMAGE), conf=0.25, save=True)
result = results[0]
print(f"Detected instances: {0 if result.masks is None else len(result.masks)}")
print("Class names:", result.names)
print("Annotated output saved by Ultralytics under runs/segment/predict.")
