import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

X, y = load_digits(return_X_y=True)
X_scaled = StandardScaler().fit_transform(X)

pca_full = PCA().fit(X_scaled)
cumulative = pca_full.explained_variance_ratio_.cumsum()

for threshold in (0.80, 0.90, 0.95, 0.99):
    count = (cumulative >= threshold).argmax() + 1
    print(f"Components for {threshold:.0%} variance: {count}")

# Compare a 2D projection with a 95%-variance representation.
pca_2d = PCA(n_components=2)
X_2d = pca_2d.fit_transform(X_scaled)
pca_95 = PCA(n_components=0.95)
X_95 = pca_95.fit_transform(X_scaled)
print("\nOriginal feature count:", X.shape[1])
print("Features in 2D projection:", X_2d.shape[1])
print("Features retaining 95% variance:", X_95.shape[1])

plt.figure(figsize=(8, 6))
plt.scatter(X_2d[:, 0], X_2d[:, 1], c=y, cmap="tab10", s=12)
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("Digits Dataset Projected onto Two Principal Components")
plt.colorbar(label="Digit class")
plt.tight_layout()
plt.show()
