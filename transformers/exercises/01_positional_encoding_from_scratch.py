"""Create and visualize sinusoidal positional encodings."""
import numpy as np
import matplotlib.pyplot as plt

def positional_encoding(length, depth):
    positions = np.arange(length)[:, None]
    dimensions = np.arange(depth)[None, :]
    rates = 1 / np.power(10000, (2 * (dimensions // 2)) / depth)
    angles = positions * rates
    encoding = np.zeros((length, depth))
    encoding[:, 0::2] = np.sin(angles[:, 0::2])
    encoding[:, 1::2] = np.cos(angles[:, 1::2])
    return encoding

encoding = positional_encoding(length=40, depth=32)
print("Encoding shape:", encoding.shape)
print("First position:", np.round(encoding[0, :8], 3))

plt.figure(figsize=(10, 5))
plt.imshow(encoding, aspect="auto", cmap="viridis")
plt.title("Sinusoidal positional encoding")
plt.xlabel("Embedding dimension")
plt.ylabel("Token position")
plt.colorbar(label="Encoding value")
plt.tight_layout()
plt.show()
