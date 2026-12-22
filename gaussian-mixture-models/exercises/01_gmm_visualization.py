import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

# Generate sample data
X, _ = make_blobs(
    n_samples=500,
    centers=3,
    cluster_std=[1.0, 1.5, 0.8],
    random_state=42
)

# Scale the data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train GMM
gmm = GaussianMixture(
    n_components=3,
    covariance_type="full",
    random_state=42
)

gmm.fit(X_scaled)

# Predict cluster labels
labels = gmm.predict(X_scaled)

# Get Gaussian means
centres = gmm.means_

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
    marker="X",
    s=200,
    color="red",
    label="Gaussian Means"
)

plt.title("Gaussian Mixture Model Clustering")
plt.xlabel("Feature 1 (scaled)")
plt.ylabel("Feature 2 (scaled)")
plt.legend()
plt.show()