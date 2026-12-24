import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans, Birch
from sklearn.preprocessing import StandardScaler

# Generate data
X, _ = make_blobs(
    n_samples=1000,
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

# BIRCH
birch = Birch(
    threshold=0.5,
    branching_factor=50,
    n_clusters=4
)

birch_labels = birch.fit_predict(X)

# Compare
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].scatter(
    X[:, 0],
    X[:, 1],
    c=kmeans_labels,
    cmap="viridis",
    s=20
)
axes[0].set_title("K-Means")

axes[1].scatter(
    X[:, 0],
    X[:, 1],
    c=birch_labels,
    cmap="viridis",
    s=20
)
axes[1].set_title("BIRCH")

plt.tight_layout()
plt.show()