import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.preprocessing import StandardScaler

# Generate a small dataset
X, _ = make_blobs(
    n_samples=50,
    centers=3,
    random_state=42
)

X = StandardScaler().fit_transform(X)

# Calculate pairwise squared Euclidean distances
distances = euclidean_distances(X, squared=True)

# Affinity Propagation uses negative squared distances
similarity = -distances

print("Similarity matrix shape:", similarity.shape)
print("Similarity of a point with itself:", similarity[0, 0])
print("Similarity between first two points:", similarity[0, 1])

# Visualize similarity matrix
plt.figure(figsize=(7, 6))

plt.imshow(
    similarity,
    cmap="viridis",
    aspect="auto"
)

plt.colorbar(label="Similarity")
plt.title("Pairwise Similarity Matrix")
plt.xlabel("Data point")
plt.ylabel("Data point")
plt.show()