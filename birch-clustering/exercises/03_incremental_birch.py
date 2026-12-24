import matplotlib.pyplot as plt
import numpy as np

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

X = StandardScaler().fit_transform(X)

# Create BIRCH without final global clustering
model = Birch(
    threshold=0.5,
    branching_factor=50,
    n_clusters=None
)

# Divide data into batches
batches = np.array_split(X, 5)

# Learn incrementally
for i, batch in enumerate(batches):
    model.partial_fit(batch)
    print(f"Processed batch {i + 1}")

# Assign clusters after processing all batches
labels = model.predict(X)

print("Number of predicted subclusters:", len(set(labels)))

# Visualize
plt.scatter(
    X[:, 0],
    X[:, 1],
    c=labels,
    cmap="viridis",
    s=20
)

plt.title("Incremental BIRCH Clustering")
plt.show()