import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
from sklearn.metrics import calinski_harabasz_score
from sklearn.preprocessing import StandardScaler

X, _ = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=1.5,
    random_state=42
)

X = StandardScaler().fit_transform(X)

k_values = range(2, 10)
scores = []

for k in k_values:

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(X)

    score = calinski_harabasz_score(X, labels)
    scores.append(score)

    print(f"Clusters: {k}, CH Score: {score:.2f}")

plt.plot(list(k_values), scores, marker="o")
plt.xlabel("Number of Clusters")
plt.ylabel("Calinski-Harabasz Score")
plt.title("Calinski-Harabasz Score vs Number of Clusters")
plt.show()