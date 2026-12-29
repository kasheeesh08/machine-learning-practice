"""Inspect instance masks, their shapes, and pixel coverage."""
from pathlib import Path
from urllib.request import urlretrieve
import numpy as np
from ultralytics import YOLO

IMAGE = Path("bus.jpg")
if not IMAGE.exists():
    urlretrieve("https://ultralytics.com/images/bus.jpg", IMAGE)

model = YOLO("yolo11n-seg.pt")
result = model.predict(str(IMAGE), conf=0.25, verbose=False)[0]
if result.masks is None:
    print("No masks detected. Try a lower confidence threshold.")
else:
    masks = result.masks.data.cpu().numpy()
    print("Mask tensor shape:", masks.shape)
    for index, mask in enumerate(masks):
        area = int(np.count_nonzero(mask > 0.5))
        class_id = int(result.boxes.cls[index])
        print(f"Instance {index + 1}: class={result.names[class_id]}, mask_pixels={area}")
    result.show()
