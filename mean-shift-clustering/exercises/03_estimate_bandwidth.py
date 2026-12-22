import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.cluster import MeanShift, estimate_bandwidth
from sklearn.preprocessing import StandardScaler

X, _ = make_blobs(
    n_samples=500,
    centers=4,
    cluster_std=0.8,
    random_state=42
)

X = StandardScaler().fit_transform(X)

# Estimate bandwidth
estimated_bandwidth = estimate_bandwidth(
    X,
    quantile=0.2,
    n_samples=300,
    random_state=42
)

print("Estimated bandwidth:", estimated_bandwidth)

# Train model
model = MeanShift(bandwidth=estimated_bandwidth)

labels = model.fit_predict(X)

print("Number of clusters:", len(set(labels)))

# Visualize
plt.scatter(
    X[:, 0],
    X[:, 1],
    c=labels,
    cmap="viridis"
)

plt.scatter(
    model.cluster_centers_[:, 0],
    model.cluster_centers_[:, 1],
    color="red",
    marker="X",
    s=200
)

plt.title("Mean Shift with Estimated Bandwidth")
plt.show()