import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.cluster import MeanShift
from sklearn.preprocessing import StandardScaler

X, _ = make_blobs(
    n_samples=400,
    centers=4,
    cluster_std=0.8,
    random_state=42
)

X = StandardScaler().fit_transform(X)

bandwidths = [0.2, 0.4, 0.6, 0.8, 1.2, 1.8]

fig, axes = plt.subplots(2, 3, figsize=(15, 9))

for bandwidth, ax in zip(bandwidths, axes.ravel()):

    model = MeanShift(bandwidth=bandwidth)
    labels = model.fit_predict(X)

    n_clusters = len(set(labels))

    ax.scatter(
        X[:, 0],
        X[:, 1],
        c=labels,
        cmap="viridis",
        s=20
    )

    ax.scatter(
        model.cluster_centers_[:, 0],
        model.cluster_centers_[:, 1],
        color="red",
        marker="X",
        s=100
    )

    ax.set_title(
        f"Bandwidth: {bandwidth}\nClusters: {n_clusters}"
    )

plt.tight_layout()
plt.show()