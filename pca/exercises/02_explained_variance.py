import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

X, _ = load_breast_cancer(return_X_y=True)
X_scaled = StandardScaler().fit_transform(X)

pca = PCA().fit(X_scaled)
individual = pca.explained_variance_ratio_
cumulative = np.cumsum(individual)

for i, (var, cum) in enumerate(zip(individual, cumulative), start=1):
    print(f"PC{i:02d}: individual={var:.4f}, cumulative={cum:.4f}")

components_95 = np.argmax(cumulative >= 0.95) + 1
print(f"\nComponents needed to retain at least 95% variance: {components_95}")

plt.figure(figsize=(9, 5))
plt.bar(range(1, len(individual) + 1), individual, alpha=0.7, label="Individual variance")
plt.plot(range(1, len(cumulative) + 1), cumulative, marker="o", label="Cumulative variance")
plt.axhline(0.95, linestyle="--", label="95% variance")
plt.xlabel("Number of principal components")
plt.ylabel("Explained variance ratio")
plt.title("PCA Explained Variance")
plt.legend()
plt.tight_layout()
plt.show()
