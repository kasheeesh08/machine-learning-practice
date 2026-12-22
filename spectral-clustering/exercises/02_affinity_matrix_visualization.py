import matplotlib.pyplot as plt

from sklearn.datasets import make_moons
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.preprocessing import StandardScaler

# Generate data
X, _ = make_moons(
    n_samples=100,
    noise=0.08,
    random_state=42
)

X = StandardScaler().fit_transform(X)

# Calculate similarity using RBF kernel
affinity_matrix = rbf_kernel(
    X,
    gamma=1.0
)

print("Affinity matrix shape:", affinity_matrix.shape)
print("Similarity between first two points:",
      affinity_matrix[0, 1])

# Visualize the matrix
plt.figure(figsize=(7, 6))

plt.imshow(
    affinity_matrix,
    cmap="viridis",
    aspect="auto"
)

plt.colorbar(label="Similarity")
plt.title("RBF Affinity Matrix")
plt.xlabel("Data point index")
plt.ylabel("Data point index")
plt.show()