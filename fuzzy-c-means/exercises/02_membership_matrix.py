import numpy as np
import skfuzzy as fuzz
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler

X, _ = make_blobs(
    n_samples=15,
    centers=3,
    random_state=42
)

X = StandardScaler().fit_transform(X)

centers, membership, *_ = fuzz.cluster.cmeans(
    X.T,
    c=3,
    m=2,
    error=0.005,
    maxiter=1000
)

print("Membership matrix shape:", membership.shape)

for i in range(X.shape[0]):
    values = membership[:, i]

    print(f"\nData point {i + 1}")
    print("Membership:", np.round(values, 3))
    print("Sum:", round(values.sum(), 3))
    print("Assigned cluster:", np.argmax(values) + 1)