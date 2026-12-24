import numpy as np
import matplotlib.pyplot as plt
import skfuzzy as fuzz

from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

X, _ = make_blobs(
    n_samples=300,
    centers=3,
    cluster_std=2.0,
    random_state=42
)

X = StandardScaler().fit_transform(X)

# K-Means
kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

kmeans_labels = kmeans.fit_predict(X)

# Fuzzy C-Means
centers, membership, *_ = fuzz.cluster.cmeans(
    X.T,
    c=3,
    m=2,
    error=0.005,
    maxiter=1000
)

fcm_labels = np.argmax(membership, axis=0)
confidence = np.max(membership, axis=0)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].scatter(
    X[:, 0], X[:, 1],
    c=kmeans_labels,
    cmap="viridis"
)
axes[0].set_title("K-Means")

axes[1].scatter(
    X[:, 0], X[:, 1],
    c=confidence,
    cmap="viridis"
)
axes[1].scatter(
    centers[:, 0],
    centers[:, 1],
    marker="X",
    s=150,
    c="red"
)
axes[1].set_title("Fuzzy C-Means: Maximum Membership")

plt.tight_layout()
plt.show()

print("Average maximum membership:", confidence.mean())