"""Explore common neural-network activation functions."""
import numpy as np
import matplotlib.pyplot as plt

x = np.linspace(-6, 6, 400)
activations = {
    "Sigmoid": 1 / (1 + np.exp(-x)),
    "Tanh": np.tanh(x),
    "ReLU": np.maximum(0, x),
    "Leaky ReLU": np.where(x > 0, x, 0.1 * x),
}

fig, axes = plt.subplots(2, 2, figsize=(10, 7))
for ax, (name, values) in zip(axes.ravel(), activations.items()):
    ax.plot(x, values)
    ax.axhline(0, linewidth=0.7)
    ax.axvline(0, linewidth=0.7)
    ax.set_title(name)
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

print("Sigmoid range: (0, 1); tanh range: (-1, 1); ReLU range: [0, infinity).")
