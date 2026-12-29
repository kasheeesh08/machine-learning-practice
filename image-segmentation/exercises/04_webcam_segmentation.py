"""Run live instance segmentation using a webcam."""
import cv2
from ultralytics import YOLO

model = YOLO("yolo11n-seg.pt")
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise SystemExit("Could not open webcam. Check permissions or camera index.")

try:
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Could not read a webcam frame.")
            break
        result = model.predict(frame, conf=0.35, verbose=False)[0]
        annotated = result.plot()
        cv2.imshow("YOLO instance segmentation - press Q to quit", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
finally:
    cap.release()
    cv2.destroyAllWindows()
