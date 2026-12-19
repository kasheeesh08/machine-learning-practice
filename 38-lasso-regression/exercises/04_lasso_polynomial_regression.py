import numpy as np
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import Lasso

np.random.seed(42)

m = 100
X = 5 * np.random.rand(m, 1) - 2
y = 0.7 * X**2 - 2 * X + 3 + np.random.randn(m)

alphas = [0.001, 0.1, 1]

X_plot = np.linspace(X.min(), X.max(), 300).reshape(-1, 1)

plt.scatter(X, y, label="Data")

for alpha in alphas:
    model = Pipeline([
        ("poly", PolynomialFeatures(degree=16)),
        ("scale", StandardScaler()),
        ("lasso", Lasso(alpha=alpha, max_iter=200000))
    ])

    model.fit(X, y)
    predictions = model.predict(X_plot)

    plt.plot(
        X_plot,
        predictions,
        label=f"Alpha={alpha}"
    )

plt.xlabel("X")
plt.ylabel("y")
plt.title("Polynomial Regression with Lasso")
plt.legend()
plt.show()