import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


class MyKMeans:

    def __init__(self, n_clusters=2, max_iter=100, random_state=42):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.random_state = random_state
        self.centroids = None

    def assign_clusters(self, X):

        distances = np.linalg.norm(
            X[:, np.newaxis] - self.centroids,
            axis=2
        )

        return np.argmin(distances, axis=1)

    def move_centroids(self, X, labels):

        new_centroids = []

        for cluster in range(self.n_clusters):

            cluster_points = X[labels == cluster]

            if len(cluster_points) > 0:
                new_centroid = cluster_points.mean(axis=0)
            else:
                # Retain the old centroid if a cluster is empty
                new_centroid = self.centroids[cluster]

            new_centroids.append(new_centroid)

        return np.array(new_centroids)

    def fit_predict(self, X):

        rng = np.random.default_rng(self.random_state)

        random_indices = rng.choice(
            len(X),
            size=self.n_clusters,
            replace=False
        )

        self.centroids = X[random_indices].copy()

        for iteration in range(self.max_iter):

            labels = self.assign_clusters(X)

            new_centroids = self.move_centroids(X, labels)

            if np.allclose(self.centroids, new_centroids):
                self.centroids = new_centroids
                break

            self.centroids = new_centroids

        return self.assign_clusters(X)


# Load dataset
df = pd.read_csv("kmeans/reference/student_clustering.csv")

X = df[["cgpa", "iq"]].to_numpy()

model = MyKMeans(
    n_clusters=4,
    max_iter=100,
    random_state=42
)

labels = model.fit_predict(X)

print("Centroids:")
print(model.centroids)

print("\nCluster counts:")
print(pd.Series(labels).value_counts().sort_index())

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=labels,
    cmap="viridis"
)

plt.scatter(
    model.centroids[:, 0],
    model.centroids[:, 1],
    color="red",
    marker="X",
    s=200,
    label="Centroids"
)

plt.xlabel("CGPA")
plt.ylabel("IQ")
plt.title("K-Means Implemented from Scratch")
plt.legend()
plt.show()