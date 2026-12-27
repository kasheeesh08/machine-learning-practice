import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import OPTICS
from sklearn.preprocessing import StandardScaler

X, _ = make_blobs(
    n_samples=350,
    centers=4,
    cluster_std=[0.4, 0.7, 1.0, 1.4],
    random_state=42,
)
X = StandardScaler().fit_transform(X)

model = OPTICS(min_samples=10, max_eps=np.inf, cluster_method="xi", xi=0.05)
model.fit(X)

reachability = model.reachability_[model.ordering_]
ordered_labels = model.labels_[model.ordering_]
reachability = np.where(np.isfinite(reachability), reachability, np.nan)

plt.figure(figsize=(11, 5))
plt.plot(np.arange(len(reachability)), reachability, marker=".", linewidth=1)
plt.xlabel("Points in OPTICS ordering")
plt.ylabel("Reachability distance")
plt.title("OPTICS Reachability Plot")
plt.tight_layout()
plt.show()

print("Cluster labels in ordering:", np.unique(ordered_labels))
