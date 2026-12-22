import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

# Generate non-spherical data
X, _ = make_moons(
    n_samples=500,
    noise=0.08,
    random_state=42
)

X = StandardScaler().fit_transform(X)

# K-Means
kmeans = KMeans(
    n_clusters=2,
    random_state=42,
    n_init=10
)

kmeans_labels = kmeans.fit_predict(X)

# GMM
gmm = GaussianMixture(
    n_components=2,
    covariance_type="full",
    random_state=42
)

gmm_labels = gmm.fit_predict(X)

# Visualize both models
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].scatter(
    X[:, 0], X[:, 1],
    c=kmeans_labels,
    cmap="viridis"
)
axes[0].set_title("K-Means")

axes[1].scatter(
    X[:, 0], X[:, 1],
    c=gmm_labels,
    cmap="viridis"
)
axes[1].set_title("Gaussian Mixture Model")

plt.tight_layout()
plt.show()