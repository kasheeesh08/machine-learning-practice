import matplotlib.pyplot as plt

from sklearn.datasets import make_moons
from sklearn.cluster import SpectralClustering
from sklearn.preprocessing import StandardScaler

# Generate non-linear data
X, _ = make_moons(
    n_samples=500,
    noise=0.08,
    random_state=42
)

X = StandardScaler().fit_transform(X)

# Train Spectral Clustering
model = SpectralClustering(
    n_clusters=2,
    affinity="nearest_neighbors",
    n_neighbors=10,
    assign_labels="kmeans",
    random_state=42
)

labels = model.fit_predict(X)

print("Number of clusters:", len(set(labels)))

# Visualize
plt.scatter(
    X[:, 0],
    X[:, 1],
    c=labels,
    cmap="viridis",
    s=25
)

plt.title("Spectral Clustering")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.show()