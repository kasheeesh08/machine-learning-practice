import matplotlib.pyplot as plt
import numpy as np

from sklearn.datasets import make_blobs
from sklearn.cluster import AffinityPropagation
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.preprocessing import StandardScaler

X, _ = make_blobs(
    n_samples=250,
    centers=4,
    cluster_std=0.8,
    random_state=42
)

X = StandardScaler().fit_transform(X)

# Calculate pairwise similarities
similarity = -euclidean_distances(X, squared=True)

# Exclude diagonal entries when selecting preference values
off_diagonal = similarity[~np.eye(len(X), dtype=bool)]

preferences = np.percentile(
    off_diagonal,
    [10, 30, 50, 70]
)

fig, axes = plt.subplots(2, 2, figsize=(12, 10))

for preference, ax in zip(preferences, axes.ravel()):

    model = AffinityPropagation(
        preference=preference,
        damping=0.7,
        random_state=42
    )

    labels = model.fit_predict(X)

    n_clusters = len(set(labels))

    ax.scatter(
        X[:, 0],
        X[:, 1],
        c=labels,
        cmap="viridis",
        s=20
    )

    ax.set_title(
        f"Preference: {preference:.2f}\n"
        f"Clusters: {n_clusters}"
    )

plt.tight_layout()
plt.show()