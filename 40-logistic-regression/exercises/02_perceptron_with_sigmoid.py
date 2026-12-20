import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_classification

X, y = make_classification(
    n_samples=100,
    n_features=2,
    n_informative=1,
    n_redundant=0,
    n_classes=2,
    n_clusters_per_class=1,
    random_state=41,
    hypercube=False,
    class_sep=30
)


def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))


def perceptron(X, y, epochs=1000, learning_rate=0.1):
    X_bias = np.c_[np.ones(X.shape[0]), X]
    weights = np.ones(X_bias.shape[1])

    rng = np.random.default_rng(42)

    for _ in range(epochs):
        index = rng.integers(0, len(X))

        probability = sigmoid(X_bias[index] @ weights)

        error = y[index] - probability

        weights += learning_rate * error * X_bias[index]

    return weights[0], weights[1:]


intercept, coefficients = perceptron(X, y)

print("Intercept:", intercept)
print("Coefficients:", coefficients)

slope = -(coefficients[0] / coefficients[1])
bias = -(intercept / coefficients[1])

x_line = np.linspace(X[:, 0].min(), X[:, 0].max(), 100)
y_line = slope * x_line + bias

plt.scatter(X[:, 0], X[:, 1], c=y, cmap="winter")
plt.plot(x_line, y_line, color="red")
plt.title("Sigmoid-Based Decision Boundary")
plt.show()