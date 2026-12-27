import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, silhouette_samples
from sklearn.preprocessing import StandardScaler

X, _ = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=1.2,
    random_state=42
)

X = StandardScaler().fit_transform(X)

model = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

labels = model.fit_predict(X)

score = silhouette_score(X, labels)
sample_scores = silhouette_samples(X, labels)

print("Overall Silhouette Score:", round(score, 4))
print("First 10 sample scores:", sample_scores[:10])

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=labels,
    cmap="viridis"
)

plt.title(f"K-Means: Silhouette Score = {score:.3f}")
plt.show()