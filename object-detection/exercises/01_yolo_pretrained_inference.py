"""Run a pretrained YOLO model on a sample image."""
from pathlib import Path
from urllib.request import urlretrieve
from ultralytics import YOLO

IMAGE = Path(__file__).resolve().parent / "bus.jpg"
if not IMAGE.exists():
    urlretrieve("https://ultralytics.com/images/bus.jpg", IMAGE)

model = YOLO("yolo11n.pt")  # Downloads pretrained weights on first run.
results = model.predict(source=str(IMAGE), conf=0.25, save=True)
for result in results:
    print(f"Detected objects: {len(result.boxes)}")
    for box in result.boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])
        print(f"{result.names[class_id]}: {confidence:.3f}")
print("Annotated image saved under runs/detect/predict/")
