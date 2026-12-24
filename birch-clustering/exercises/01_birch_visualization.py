import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.cluster import Birch
from sklearn.preprocessing import StandardScaler

# Generate data
X, _ = make_blobs(
    n_samples=1000,
    centers=4,
    cluster_std=0.8,
    random_state=42
)

# Scale data
X = StandardScaler().fit_transform(X)

# Train BIRCH
model = Birch(
    threshold=0.5,
    branching_factor=50,
    n_clusters=4
)

labels = model.fit_predict(X)

print("Number of clusters:", len(set(labels)))
print("Subcluster centres:", model.subcluster_centers_.shape)

# Visualize
plt.scatter(
    X[:, 0],
    X[:, 1],
    c=labels,
    cmap="viridis",
    s=20
)

plt.title("BIRCH Clustering")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.show()