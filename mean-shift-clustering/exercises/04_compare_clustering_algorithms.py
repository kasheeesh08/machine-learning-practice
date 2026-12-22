import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans, MeanShift
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

X, _ = make_blobs(
    n_samples=500,
    centers=4,
    cluster_std=1.0,
    random_state=42
)

X = StandardScaler().fit_transform(X)

# K-Means
kmeans = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)
kmeans_labels = kmeans.fit_predict(X)

# GMM
gmm = GaussianMixture(
    n_components=4,
    random_state=42
)
gmm_labels = gmm.fit_predict(X)

# Mean Shift
mean_shift = MeanShift(bandwidth=0.8)
mean_shift_labels = mean_shift.fit_predict(X)

models = [
    ("K-Means", kmeans_labels),
    ("GMM", gmm_labels),
    ("Mean Shift", mean_shift_labels)
]

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

for ax, (name, labels) in zip(axes, models):

    ax.scatter(
        X[:, 0],
        X[:, 1],
        c=labels,
        cmap="viridis",
        s=20
    )

    ax.set_title(
        f"{name}\nClusters: {len(set(labels))}"
    )

plt.tight_layout()
plt.show()