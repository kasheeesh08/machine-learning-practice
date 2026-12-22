import matplotlib.pyplot as plt

from sklearn.datasets import make_moons
from sklearn.cluster import KMeans, SpectralClustering, DBSCAN
from sklearn.preprocessing import StandardScaler

# Generate data
X, _ = make_moons(
    n_samples=500,
    noise=0.08,
    random_state=42
)

X = StandardScaler().fit_transform(X)

# K-Means
kmeans = KMeans(
    n_clusters=2,
    random_state=42,
    n_init=10
)

kmeans_labels = kmeans.fit_predict(X)

# Spectral Clustering
spectral = SpectralClustering(
    n_clusters=2,
    affinity="nearest_neighbors",
    n_neighbors=10,
    random_state=42
)

spectral_labels = spectral.fit_predict(X)

# DBSCAN
dbscan = DBSCAN(
    eps=0.25,
    min_samples=5
)

dbscan_labels = dbscan.fit_predict(X)

models = [
    ("K-Means", kmeans_labels),
    ("Spectral Clustering", spectral_labels),
    ("DBSCAN", dbscan_labels)
]

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

for ax, (name, labels) in zip(axes, models):

    ax.scatter(
        X[:, 0],
        X[:, 1],
        c=labels,
        cmap="viridis",
        s=20
    )

    ax.set_title(
        f"{name}\nClusters: {len(set(labels)) - (1 if -1 in labels else 0)}"
    )

plt.tight_layout()
plt.show()