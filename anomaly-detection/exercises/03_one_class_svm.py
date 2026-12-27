import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

X, _ = make_blobs(n_samples=350, centers=1, cluster_std=1.0, random_state=42)
rng = np.random.RandomState(42)
X = np.vstack([X, rng.uniform(-8, 8, size=(25, 2))])
X = StandardScaler().fit_transform(X)

model = OneClassSVM(kernel="rbf", gamma="scale", nu=0.06)
predictions = model.fit_predict(X)  # 1 = inlier, -1 = outlier
scores = model.decision_function(X)  # lower scores indicate more anomalous points

normal = predictions == 1
anomaly = predictions == -1
print(f"Detected anomalies: {anomaly.sum()} / {len(X)}")
print("Lowest decision scores:", np.sort(scores)[:10])

plt.scatter(X[normal, 0], X[normal, 1], label="Inliers", alpha=0.7)
plt.scatter(X[anomaly, 0], X[anomaly, 1], label="Detected anomalies", marker="x", s=70)
plt.title("One-Class SVM")
plt.legend()
plt.show()
