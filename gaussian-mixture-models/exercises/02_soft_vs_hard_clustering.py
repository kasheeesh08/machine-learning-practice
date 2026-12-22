import numpy as np
from sklearn.datasets import make_blobs
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

X, _ = make_blobs(
    n_samples=20,
    centers=3,
    cluster_std=2.0,
    random_state=42
)

X = StandardScaler().fit_transform(X)

gmm = GaussianMixture(
    n_components=3,
    random_state=42
)

gmm.fit(X)

# Hard assignments
hard_labels = gmm.predict(X)

# Soft assignments
probabilities = gmm.predict_proba(X)

for i in range(len(X)):
    print(f"\nData point {i + 1}")
    print("Hard cluster:", hard_labels[i])
    print("Probabilities:", np.round(probabilities[i], 3))
    print("Probability sum:", round(probabilities[i].sum(), 3))