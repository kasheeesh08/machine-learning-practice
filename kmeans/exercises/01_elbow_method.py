import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans

# Load dataset
df = pd.read_csv("kmeans/reference/student_clustering.csv")

X = df[["cgpa", "iq"]]

wcss = []

for k in range(1, 11):
    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    model.fit(X)

    wcss.append(model.inertia_)

print("WCSS values:", wcss)

plt.plot(range(1, 11), wcss, marker="o")
plt.xlabel("Number of clusters (K)")
plt.ylabel("WCSS / Inertia")
plt.title("Elbow Method")
plt.xticks(range(1, 11))
plt.show()