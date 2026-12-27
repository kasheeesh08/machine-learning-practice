import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler

wine = load_wine()
X = StandardScaler().fit_transform(wine.data)
y = wine.target

lda = LinearDiscriminantAnalysis(n_components=2)
X_lda = lda.fit_transform(X, y)

plt.figure(figsize=(8, 6))
for label, name in enumerate(wine.target_names):
    plt.scatter(X_lda[y == label, 0], X_lda[y == label, 1], label=name, alpha=0.8)
plt.xlabel("Linear Discriminant 1")
plt.ylabel("Linear Discriminant 2")
plt.title("LDA: Wine Dataset Projected to 2D")
plt.legend()
plt.tight_layout()
plt.show()

print("Explained variance ratio:", lda.explained_variance_ratio_)
