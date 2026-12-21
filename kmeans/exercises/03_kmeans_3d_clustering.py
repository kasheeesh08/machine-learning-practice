import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans

centroids = [
    (-5, -5, 5),
    (5, 5, -5),
    (3.5, -2.5, 4),
    (-2.5, 2.5, -4)
]

X, y = make_blobs(
    n_samples=200,
    centers=centroids,
    cluster_std=1,
    n_features=3,
    random_state=1
)

model = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

labels = model.fit_predict(X)

df = pd.DataFrame(X, columns=["col1", "col2", "col3"])
df["cluster"] = labels

print(df.head())

fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection="3d")

scatter = ax.scatter(
    df["col1"],
    df["col2"],
    df["col3"],
    c=df["cluster"],
    cmap="viridis"
)

centers = model.cluster_centers_

ax.scatter(
    centers[:, 0],
    centers[:, 1],
    centers[:, 2],
    color="red",
    marker="X",
    s=200,
    label="Centroids"
)

ax.set_xlabel("Feature 1")
ax.set_ylabel("Feature 2")
ax.set_zlabel("Feature 3")

ax.set_title("K-Means Clustering in 3D")
ax.legend()

plt.show()