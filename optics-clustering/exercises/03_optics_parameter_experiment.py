import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import OPTICS
from sklearn.preprocessing import StandardScaler

X, _ = make_blobs(
    n_samples=350,
    centers=4,
    cluster_std=[0.4, 0.7, 1.0, 1.4],
    random_state=42,
)
X = StandardScaler().fit_transform(X)

min_samples_values = [5, 10, 15, 20, 30]
fig, axes = plt.subplots(1, len(min_samples_values), figsize=(17, 4))

for ax, min_samples in zip(axes, min_samples_values):
    model = OPTICS(
        min_samples=min_samples,
        max_eps=1.0,
        cluster_method="xi",
        xi=0.05,
    )
    labels = model.fit_predict(X)
    clusters = len(set(labels) - {-1})
    noise = (labels == -1).sum()

    ax.scatter(X[:, 0], X[:, 1], c=labels, cmap="tab10", s=16)
    ax.set_title(f"min_samples={min_samples}\nclusters={clusters}, noise={noise}")

plt.tight_layout()
plt.show()
