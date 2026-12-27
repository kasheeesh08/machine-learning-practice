import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler

X, y = load_wine(return_X_y=True)
X = StandardScaler().fit_transform(X)

X_pca = PCA(n_components=2).fit_transform(X)
X_lda = LinearDiscriminantAnalysis(n_components=2).fit_transform(X, y)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for label, name in enumerate(load_wine().target_names):
    axes[0].scatter(X_pca[y == label, 0], X_pca[y == label, 1], label=name, alpha=0.8)
    axes[1].scatter(X_lda[y == label, 0], X_lda[y == label, 1], label=name, alpha=0.8)
axes[0].set_title("PCA (unsupervised)")
axes[1].set_title("LDA (supervised)")
for ax in axes:
    ax.set_xlabel("Component 1")
    ax.set_ylabel("Component 2")
    ax.legend()
plt.tight_layout()
plt.show()
