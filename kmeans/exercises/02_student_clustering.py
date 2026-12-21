import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans

df = pd.read_csv("kmeans/reference/student_clustering.csv")

X = df[["cgpa", "iq"]]

model = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

labels = model.fit_predict(X)

df["cluster"] = labels

print(df.head())
print("\nCluster counts:")
print(df["cluster"].value_counts())

plt.figure(figsize=(9, 6))

plt.scatter(
    df["cgpa"],
    df["iq"],
    c=df["cluster"],
    cmap="viridis"
)

centroids = model.cluster_centers_

plt.scatter(
    centroids[:, 0],
    centroids[:, 1],
    marker="X",
    s=200,
    color="red",
    label="Centroids"
)

plt.xlabel("CGPA")
plt.ylabel("IQ")
plt.title("Student Clustering using K-Means")
plt.legend()
plt.show()