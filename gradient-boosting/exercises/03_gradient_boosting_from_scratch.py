import numpy as np
import matplotlib.pyplot as plt

from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error

np.random.seed(42)

X = np.random.rand(100, 1) - 0.5
y = 3 * X[:, 0] ** 2 + 0.05 * np.random.randn(100)

learning_rate = 0.1
n_estimators = 50
max_depth = 2

# Initial prediction
initial_prediction = np.mean(y)

# Current predictions for training data
y_pred = np.full(len(y), initial_prediction, dtype=float)

trees = []

for i in range(n_estimators):

    # Calculate residuals using current predictions
    residuals = y - y_pred

    # Fit a tree to residuals
    tree = DecisionTreeRegressor(
        max_depth=max_depth,
        random_state=42
    )

    tree.fit(X, residuals)
    trees.append(tree)

    # Update predictions
    update = tree.predict(X)
    y_pred += learning_rate * update

    mse = mean_squared_error(y, y_pred)
    print(f"Tree {i + 1}: MSE = {mse:.5f}")

# Predictions on a smooth range
X_test = np.linspace(-0.5, 0.5, 500).reshape(-1, 1)

test_predictions = np.full(
    len(X_test),
    initial_prediction,
    dtype=float
)

for tree in trees:
    test_predictions += learning_rate * tree.predict(X_test)

plt.scatter(X[:, 0], y, label="Actual data")
plt.plot(
    X_test[:, 0],
    test_predictions,
    color="red",
    label="Gradient Boosting"
)

plt.xlabel("X")
plt.ylabel("y")
plt.title("Gradient Boosting from Scratch")
plt.legend()
plt.show()