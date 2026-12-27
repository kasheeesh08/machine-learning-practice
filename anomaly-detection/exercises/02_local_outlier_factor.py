import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_blobs
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

X, _ = make_blobs(n_samples=350, centers=2, cluster_std=[0.7, 1.2], random_state=42)
rng = np.random.RandomState(42)
X = np.vstack([X, rng.uniform(-8, 8, size=(25, 2))])
X = StandardScaler().fit_transform(X)

model = LocalOutlierFactor(n_neighbors=20, contamination=0.06)
predictions = model.fit_predict(X)  # 1 = inlier, -1 = outlier
lof_scores = -model.negative_outlier_factor_  # larger = more anomalous

normal = predictions == 1
anomaly = predictions == -1
print(f"Detected anomalies: {anomaly.sum()} / {len(X)}")
print("Largest LOF scores:", np.sort(lof_scores)[-10:])

plt.scatter(X[normal, 0], X[normal, 1], label="Inliers", alpha=0.7)
plt.scatter(X[anomaly, 0], X[anomaly, 1], label="Detected anomalies", marker="x", s=70)
plt.title("Local Outlier Factor (LOF)")
plt.legend()
plt.show()
