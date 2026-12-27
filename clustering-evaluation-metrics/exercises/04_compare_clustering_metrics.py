import pandas as pd

from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)

X, _ = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=1.3,
    random_state=42
)

X = StandardScaler().fit_transform(X)

models = {
    "K-Means": KMeans(
        n_clusters=4,
        random_state=42,
        n_init=10
    ),
    "Agglomerative": AgglomerativeClustering(n_clusters=4),
    "DBSCAN": DBSCAN(eps=0.5, min_samples=5)
}

results = []

for name, model in models.items():

    labels = model.fit_predict(X)

    # Exclude noise points for DBSCAN metric calculations.
    mask = labels != -1
    X_valid = X[mask]
    labels_valid = labels[mask]

    n_clusters = len(set(labels_valid))

    if n_clusters < 2 or n_clusters >= len(labels_valid):
        print(f"{name}: Not enough valid clusters for evaluation.")
        continue

    results.append({
        "Algorithm": name,
        "Clusters": n_clusters,
        "Silhouette": silhouette_score(X_valid, labels_valid),
        "Davies-Bouldin": davies_bouldin_score(X_valid, labels_valid),
        "Calinski-Harabasz": calinski_harabasz_score(
            X_valid, labels_valid
        )
    })

df = pd.DataFrame(results)

print("\nClustering Algorithm Comparison")
print(df.round(4).to_string(index=False))