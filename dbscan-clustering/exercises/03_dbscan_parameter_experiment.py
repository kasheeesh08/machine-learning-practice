import matplotlib.pyplot as plt

from sklearn.datasets import make_moons
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN

X, y = make_moons(
    n_samples=400,
    noise=0.08,
    random_state=42
)

X = StandardScaler().fit_transform(X)

eps_values = [0.1, 0.2, 0.3, 0.5]
min_samples_values = [3, 5, 10]

fig, axes = plt.subplots(
    len(min_samples_values),
    len(eps_values),
    figsize=(15, 10)
)

for i, min_samples in enumerate(min_samples_values):

    for j, eps in enumerate(eps_values):

        model = DBSCAN(
            eps=eps,
            min_samples=min_samples
        )

        labels = model.fit_predict(X)

        n_clusters = len(set(labels)) - (
            1 if -1 in labels else 0
        )

        n_noise = sum(labels == -1)

        ax = axes[i, j]

        ax.scatter(
            X[:, 0],
            X[:, 1],
            c=labels,
            cmap="viridis",
            s=15
        )

        ax.set_title(
            f"eps={eps}, min_samples={min_samples}\n"
            f"Clusters={n_clusters}, Noise={n_noise}"
        )

plt.tight_layout()
plt.show()