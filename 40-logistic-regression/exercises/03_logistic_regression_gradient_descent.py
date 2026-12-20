import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

X, y = make_classification(
    n_samples=100,
    n_features=2,
    n_informative=1,
    n_redundant=0,
    n_classes=2,
    n_clusters_per_class=1,
    random_state=41,
    hypercube=False,
    class_sep=20
)


def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))


def gradient_descent(X, y, learning_rate=0.5, epochs=5000):
    X_bias = np.c_[np.ones(X.shape[0]), X]
    weights = np.ones(X_bias.shape[1])

    for _ in range(epochs):
        probabilities = sigmoid(X_bias @ weights)

        gradient = X_bias.T @ (y - probabilities)
        gradient /= X_bias.shape[0]

        weights += learning_rate * gradient

    return weights[0], weights[1:]


intercept, coefficients = gradient_descent(X, y)

print("Custom intercept:", intercept)
print("Custom coefficients:", coefficients)

# Compare with scikit-learn
sk_model = LogisticRegression(
    C=1e6,
    solver="lbfgs",
    max_iter=10000
)

sk_model.fit(X, y)

print("\nScikit-learn intercept:", sk_model.intercept_)
print("Scikit-learn coefficients:", sk_model.coef_)

# Decision boundary from custom model
slope = -(coefficients[0] / coefficients[1])
bias = -(intercept / coefficients[1])

x_line = np.linspace(X[:, 0].min(), X[:, 0].max(), 100)
y_line = slope * x_line + bias

# Decision boundary from scikit-learn
sk_slope = -(sk_model.coef_[0][0] / sk_model.coef_[0][1])
sk_bias = -(sk_model.intercept_[0] / sk_model.coef_[0][1])

sk_y_line = sk_slope * x_line + sk_bias

plt.scatter(X[:, 0], X[:, 1], c=y, cmap="winter")
plt.plot(x_line, y_line, color="red", label="Custom Gradient Descent")
plt.plot(x_line, sk_y_line, color="black", label="Scikit-learn")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.title("Logistic Regression Decision Boundaries")
plt.legend()
plt.show()