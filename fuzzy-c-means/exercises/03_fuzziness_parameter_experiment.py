import matplotlib.pyplot as plt
import skfuzzy as fuzz
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler

X, _ = make_blobs(
    n_samples=300,
    centers=3,
    cluster_std=1.5,
    random_state=42
)

X = StandardScaler().fit_transform(X)

m_values = [1.5, 2, 2.5, 3]

fig, axes = plt.subplots(2, 2, figsize=(12, 9))

for ax, m in zip(axes.ravel(), m_values):
    centers, membership, *_ = fuzz.cluster.cmeans(
        X.T,
        c=3,
        m=m,
        error=0.005,
        maxiter=1000
    )

    labels = membership.argmax(axis=0)

    ax.scatter(X[:, 0], X[:, 1], c=labels, cmap="viridis")
    ax.scatter(
        centers[:, 0],
        centers[:, 1],
        marker="X",
        s=150,
        c="red"
    )
    ax.set_title(f"Fuzziness parameter m = {m}")

plt.tight_layout()
plt.show()