import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

X, _ = make_blobs(
    n_samples=500,
    centers=4,
    cluster_std=1.5,
    random_state=42
)

X = StandardScaler().fit_transform(X)

components = range(1, 11)

aic_scores = []
bic_scores = []

for k in components:
    gmm = GaussianMixture(
        n_components=k,
        random_state=42,
        n_init=5
    )

    gmm.fit(X)

    aic_scores.append(gmm.aic(X))
    bic_scores.append(gmm.bic(X))

best_aic = list(components)[aic_scores.index(min(aic_scores))]
best_bic = list(components)[bic_scores.index(min(bic_scores))]

print("Best components according to AIC:", best_aic)
print("Best components according to BIC:", best_bic)

plt.plot(components, aic_scores, marker="o", label="AIC")
plt.plot(components, bic_scores, marker="o", label="BIC")

plt.xlabel("Number of Gaussian Components")
plt.ylabel("Score (lower is better)")
plt.title("Choosing GMM Components")
plt.xticks(list(components))
plt.legend()
plt.show()