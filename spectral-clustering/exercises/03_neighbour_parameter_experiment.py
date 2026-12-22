import matplotlib.pyplot as plt

from sklearn.datasets import make_moons
from sklearn.cluster import SpectralClustering
from sklearn.preprocessing import StandardScaler

X, _ = make_moons(
    n_samples=500,
    noise=0.08,
    random_state=42
)

X = StandardScaler().fit_transform(X)

neighbour_values = [3, 5, 8, 10, 15, 25]

fig, axes = plt.subplots(2, 3, figsize=(15, 9))

for n, ax in zip(neighbour_values, axes.ravel()):

    model = SpectralClustering(
        n_clusters=2,
        affinity="nearest_neighbors",
        n_neighbors=n,
        assign_labels="kmeans",
        random_state=42
    )

    labels = model.fit_predict(X)

    ax.scatter(
        X[:, 0],
        X[:, 1],
        c=labels,
        cmap="viridis",
        s=15
    )

    ax.set_title(f"Number of neighbours: {n}")

plt.tight_layout()
plt.show()