import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler

X, _ = make_blobs(n_samples=400, centers=1, cluster_std=1.0, random_state=42)
rng = np.random.RandomState(42)
outliers = rng.uniform(low=-8, high=8, size=(25, 2))
X = np.vstack([X, outliers])
X = StandardScaler().fit_transform(X)

model = IsolationForest(contamination=0.06, random_state=42)
predictions = model.fit_predict(X)  # 1 = inlier, -1 = outlier
scores = model.decision_function(X)  # lower scores are more anomalous

normal = predictions == 1
anomaly = predictions == -1
print(f"Detected anomalies: {anomaly.sum()} / {len(X)}")
print("Lowest anomaly scores:", np.sort(scores)[:10])

plt.scatter(X[normal, 0], X[normal, 1], label="Inliers", alpha=0.7)
plt.scatter(X[anomaly, 0], X[anomaly, 1], label="Detected anomalies", marker="x", s=70)
plt.title("Isolation Forest")
plt.legend()
plt.show()
