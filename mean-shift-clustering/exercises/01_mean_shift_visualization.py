import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.cluster import MeanShift
from sklearn.preprocessing import StandardScaler

# Generate data
X, _ = make_blobs(
    n_samples=500,
    centers=4,
    cluster_std=0.8,
    random_state=42
)

# Scale data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train Mean Shift
mean_shift = MeanShift(bandwidth=0.8)

labels = mean_shift.fit_predict(X_scaled)

# Cluster centres
centres = mean_shift.cluster_centers_

print("Number of clusters:", len(set(labels)))
print("Cluster centres:\n", centres)

# Visualize
plt.scatter(
    X_scaled[:, 0],
    X_scaled[:, 1],
    c=labels,
    cmap="viridis",
    alpha=0.7
)

plt.scatter(
    centres[:, 0],
    centres[:, 1],
    color="red",
    marker="X",
    s=200,
    label="Cluster centres"
)

plt.title("Mean Shift Clustering")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.show()