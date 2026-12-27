import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.cluster import DBSCAN, OPTICS
from sklearn.preprocessing import StandardScaler

X, _ = make_moons(n_samples=400, noise=0.08, random_state=42)
X = StandardScaler().fit_transform(X)

models = {
    "DBSCAN": DBSCAN(eps=0.25, min_samples=5),
    "OPTICS": OPTICS(min_samples=5, max_eps=1.0, cluster_method="xi", xi=0.05),
}

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, (name, model) in zip(axes, models.items()):
    labels = model.fit_predict(X)
    clusters = len(set(labels) - {-1})
    noise = (labels == -1).sum()
    ax.scatter(X[:, 0], X[:, 1], c=labels, cmap="tab10", s=20)
    ax.set_title(f"{name}\nclusters={clusters}, noise={noise}")
    ax.set_xlabel("Feature 1 (scaled)")
    ax.set_ylabel("Feature 2 (scaled)")

plt.tight_layout()
plt.show()
