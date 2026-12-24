import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.cluster import AffinityPropagation
from sklearn.preprocessing import StandardScaler

# Generate data
X, _ = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=0.8,
    random_state=42
)

X = StandardScaler().fit_transform(X)

# Train model
model = AffinityPropagation(
    damping=0.7,
    random_state=42
)

labels = model.fit_predict(X)

# Get exemplar indices
exemplar_indices = model.cluster_centers_indices_

print("Number of clusters:", len(set(labels)))
print("Exemplar indices:", exemplar_indices)

# Visualize
plt.scatter(
    X[:, 0],
    X[:, 1],
    c=labels,
    cmap="viridis",
    s=25
)

if exemplar_indices is not None:
    exemplars = X[exemplar_indices]

    plt.scatter(
        exemplars[:, 0],
        exemplars[:, 1],
        marker="X",
        color="red",
        s=200,
        label="Exemplars"
    )

plt.title("Affinity Propagation Clustering")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.show()