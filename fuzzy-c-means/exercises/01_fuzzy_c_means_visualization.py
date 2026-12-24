import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
import skfuzzy as fuzz

X, _ = make_blobs(
    n_samples=300,
    centers=3,
    cluster_std=1.5,
    random_state=42
)

X = StandardScaler().fit_transform(X)

# scikit-fuzzy expects (features, samples), not (samples, features)
data = X.T

centers, membership, initial_membership, distances, objective, iterations, fpc = (
    fuzz.cluster.cmeans(
        data,
        c=3,
        m=2,
        error=0.005,
        maxiter=1000,
        init=None
    )
)

labels = np.argmax(membership, axis=0)

plt.scatter(X[:, 0], X[:, 1], c=labels, cmap="viridis")
plt.scatter(
    centers[:, 0],
    centers[:, 1],
    marker="X",
    s=250,
    c="red",
    label="Cluster Centers"
)

plt.title("Fuzzy C-Means Clustering")
plt.legend()
plt.show()

print("Number of iterations:", iterations)
print("Fuzzy Partition Coefficient:", fpc)
