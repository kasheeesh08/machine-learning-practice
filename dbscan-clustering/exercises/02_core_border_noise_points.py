import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_moons
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler

X, y = make_moons(
    n_samples=300,
    noise=0.08,
    random_state=42
)

X = StandardScaler().fit_transform(X)

model = DBSCAN(
    eps=0.3,
    min_samples=5
)

labels = model.fit_predict(X)

# Identify core points
core_indices = model.core_sample_indices_

core_mask = np.zeros(len(X), dtype=bool)
core_mask[core_indices] = True

# Identify noise points
noise_mask = labels == -1

# Border points are non-core points that are not noise
border_mask = (~core_mask) & (~noise_mask)

print("Core points:", core_mask.sum())
print("Border points:", border_mask.sum())
print("Noise points:", noise_mask.sum())

plt.figure(figsize=(9, 6))

plt.scatter(
    X[core_mask, 0],
    X[core_mask, 1],
    label="Core points",
    s=35
)

plt.scatter(
    X[border_mask, 0],
    X[border_mask, 1],
    label="Border points",
    s=35
)

plt.scatter(
    X[noise_mask, 0],
    X[noise_mask, 1],
    label="Noise points",
    marker="x",
    s=50
)

plt.title("Core, Border and Noise Points")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.show()