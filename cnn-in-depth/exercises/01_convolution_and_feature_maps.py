import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import convolve2d
from sklearn.datasets import load_digits

image = load_digits().images[0]
kernels = {
    "Horizontal edges": np.array([[-1,-1,-1],[0,0,0],[1,1,1]]),
    "Vertical edges": np.array([[-1,0,1],[-1,0,1],[-1,0,1]]),
    "Sharpen": np.array([[0,-1,0],[-1,5,-1],[0,-1,0]])
}
fig, axes = plt.subplots(1, 4, figsize=(12, 3))
axes[0].imshow(image, cmap="gray"); axes[0].set_title("Original")
axes[0].axis("off")
for ax, (name, kernel) in zip(axes[1:], kernels.items()):
    fmap = convolve2d(image, kernel, mode="same", boundary="symm")
    ax.imshow(fmap, cmap="gray"); ax.set_title(name); ax.axis("off")
plt.tight_layout(); plt.show()
