import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans, AffinityPropagation
from sklearn.preprocessing import StandardScaler

# Generate data
X, _ = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=0.8,
    random_state=42
)

X = StandardScaler().fit_transform(X)

# K-Means
kmeans = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

kmeans_labels = kmeans.fit_predict(X)

# Affinity Propagation
affinity = AffinityPropagation(
    damping=0.7,
    random_state=42
)

affinity_labels = affinity.fit_predict(X)

# Compare visualizations
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].scatter(
    X[:, 0],
    X[:, 1],
    c=kmeans_labels,
    cmap="viridis",
    s=20
)

axes[0].scatter(
    kmeans.cluster_centers_[:, 0],
    kmeans.cluster_centers_[:, 1],
    marker="X",
    color="red",
    s=150
)

axes[0].set_title("K-Means: 4 clusters")

axes[1].scatter(
    X[:, 0],
    X[:, 1],
    c=affinity_labels,
    cmap="viridis",
    s=20
)

indices = affinity.cluster_centers_indices_

if indices is not None:
    axes[1].scatter(
        X[indices, 0],
        X[indices, 1],
        marker="X",
        color="red",
        s=150
    )

axes[1].set_title(
    f"Affinity Propagation: {len(set(affinity_labels))} clusters"
)

plt.tight_layout()
plt.show()