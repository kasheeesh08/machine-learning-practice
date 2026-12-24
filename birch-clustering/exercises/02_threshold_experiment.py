import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.cluster import Birch
from sklearn.preprocessing import StandardScaler

X, _ = make_blobs(
    n_samples=800,
    centers=4,
    cluster_std=0.8,
    random_state=42
)

X = StandardScaler().fit_transform(X)

thresholds = [0.1, 0.3, 0.5, 0.8, 1.2, 1.8]

fig, axes = plt.subplots(2, 3, figsize=(15, 9))

for threshold, ax in zip(thresholds, axes.ravel()):

    model = Birch(
        threshold=threshold,
        branching_factor=50,
        n_clusters=4
    )

    labels = model.fit_predict(X)

    ax.scatter(
        X[:, 0],
        X[:, 1],
        c=labels,
        cmap="viridis",
        s=15
    )

    ax.set_title(
        f"Threshold: {threshold}\n"
        f"Final clusters: {len(set(labels))}"
    )

plt.tight_layout()
plt.show()