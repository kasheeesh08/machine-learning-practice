import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score

# Generate data
X, y = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=1.2,
    random_state=42
)

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

cluster_values = range(2, 10)
scores = []

for k in cluster_values:

    model = AgglomerativeClustering(
        n_clusters=k,
        linkage="ward"
    )

    labels = model.fit_predict(X_scaled)

    score = silhouette_score(X_scaled, labels)
    scores.append(score)

    print(f"K = {k}, Silhouette Score = {score:.4f}")

# Plot results
plt.figure(figsize=(9, 5))

plt.plot(
    list(cluster_values),
    scores,
    marker="o"
)

plt.xlabel("Number of clusters")
plt.ylabel("Silhouette Score")
plt.title("Finding the Best Number of Clusters")
plt.xticks(list(cluster_values))
plt.show()

best_k = list(cluster_values)[scores.index(max(scores))]

print("\nBest K based on Silhouette Score:", best_k)