import numpy as np
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import Ridge

np.random.seed(42)

X = 5 * np.random.rand(100, 1) - 2
y = 0.7 * X**2 - 2 * X + 3 + np.random.randn(100, 1)

alphas = [0, 20, 200]

plt.scatter(X, y, label="Data")

X_plot = np.linspace(X.min(), X.max(), 300).reshape(-1, 1)

for alpha in alphas:
    model = Pipeline([
        ("poly", PolynomialFeatures(degree=16)),
        ("scale", StandardScaler()),
        ("ridge", Ridge(alpha=alpha))
    ])

    model.fit(X, y.ravel())
    predictions = model.predict(X_plot)

    plt.plot(X_plot, predictions, label=f"Alpha={alpha}")

plt.xlabel("X")
plt.ylabel("y")
plt.title("Polynomial Regression with Ridge")
plt.legend()
plt.show()