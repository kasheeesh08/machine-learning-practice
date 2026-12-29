"""Demonstrate instance masks and build a simple semantic class map."""
from pathlib import Path
from urllib.request import urlretrieve
import numpy as np
import matplotlib.pyplot as plt
from ultralytics import YOLO

IMAGE = Path("bus.jpg")
if not IMAGE.exists():
    urlretrieve("https://ultralytics.com/images/bus.jpg", IMAGE)

model = YOLO("yolo11n-seg.pt")
result = model.predict(str(IMAGE), conf=0.25, verbose=False)[0]
if result.masks is None:
    raise SystemExit("No instances detected; try another image or lower conf.")

masks = result.masks.data.cpu().numpy() > 0.5
class_ids = result.boxes.cls.cpu().numpy().astype(int)
semantic_map = np.zeros(masks.shape[1:], dtype=np.int32)
for mask, class_id in zip(masks, class_ids):
    semantic_map[mask] = class_id + 1  # 0 remains background

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].imshow(result.plot()[..., ::-1])
axes[0].set_title("Instance segmentation (each object separate)")
axes[1].imshow(semantic_map, cmap="tab20")
axes[1].set_title("Combined class map (class IDs)")
for axis in axes:
    axis.axis("off")
plt.tight_layout()
plt.show()
print("Note: this class map is a teaching approximation from instance masks, not a full semantic segmentation model.")
