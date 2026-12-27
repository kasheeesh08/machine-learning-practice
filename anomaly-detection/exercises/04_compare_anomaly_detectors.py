import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.datasets import make_blobs
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler

X, _ = make_blobs(n_samples=350, centers=2, cluster_std=1.0, random_state=42)
rng = np.random.RandomState(42)
X = np.vstack([X, rng.uniform(-9, 9, size=(25, 2))])
X = StandardScaler().fit_transform(X)

models = {
    "Isolation Forest": IsolationForest(contamination=0.06, random_state=42),
    "Local Outlier Factor": LocalOutlierFactor(n_neighbors=20, contamination=0.06),
    "One-Class SVM": OneClassSVM(kernel="rbf", gamma="scale", nu=0.06),
}

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
results = []
for ax, (name, model) in zip(axes, models.items()):
    labels = model.fit_predict(X)
    outliers = labels == -1
    results.append({"Algorithm": name, "Detected anomalies": int(outliers.sum()),
                    "Detected percentage": round(100 * outliers.mean(), 2)})
    ax.scatter(X[~outliers, 0], X[~outliers, 1], alpha=0.6, label="Inliers")
    ax.scatter(X[outliers, 0], X[outliers, 1], marker="x", s=55, label="Anomalies")
    ax.set_title(name)
    ax.legend()

plt.tight_layout()
plt.show()
print(pd.DataFrame(results).to_string(index=False))
