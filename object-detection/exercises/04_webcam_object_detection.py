"""Optional live webcam detection. Press q in the video window to quit."""
from ultralytics import YOLO

model = YOLO("yolo11n.pt")
# Requires a working webcam and OpenCV GUI support.
model.predict(source=0, show=True, conf=0.35, stream=True, verbose=False).__next__()
