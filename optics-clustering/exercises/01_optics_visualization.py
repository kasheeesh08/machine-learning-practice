import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import OPTICS
from sklearn.preprocessing import StandardScaler

# Create data with clusters of different densities.
X, _ = make_blobs(
    n_samples=400,
    centers=[(-4, -2), (0, 0), (4, 3)],
    cluster_std=[0.5, 1.0, 1.7],
    random_state=42,
)
X = StandardScaler().fit_transform(X)

model = OPTICS(min_samples=10, max_eps=1.0, cluster_method="xi", xi=0.05)
labels = model.fit_predict(X)

n_clusters = len(set(labels) - {-1})
n_noise = (labels == -1).sum()
print("Clusters found:", n_clusters)
print("Noise points:", n_noise)

plt.scatter(X[:, 0], X[:, 1], c=labels, cmap="tab10", s=25)
plt.title("OPTICS clustering (noise label = -1)")
plt.xlabel("Feature 1 (scaled)")
plt.ylabel("Feature 2 (scaled)")
plt.show()
