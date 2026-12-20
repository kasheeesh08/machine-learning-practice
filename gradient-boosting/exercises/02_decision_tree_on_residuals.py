import numpy as np
import matplotlib.pyplot as plt

from sklearn.tree import DecisionTreeRegressor, plot_tree

np.random.seed(42)

X = np.random.rand(100, 1) - 0.5
y = 3 * X[:, 0] ** 2 + 0.05 * np.random.randn(100)

initial_prediction = y.mean()
residuals = y - initial_prediction

tree = DecisionTreeRegressor(
    max_leaf_nodes=8,
    random_state=42
)

tree.fit(X, residuals)

X_test = np.linspace(-0.5, 0.5, 500).reshape(-1, 1)

tree_predictions = tree.predict(X_test)

final_predictions = initial_prediction + tree_predictions

plt.scatter(X[:, 0], y, label="Actual data")
plt.plot(
    X_test[:, 0],
    final_predictions,
    color="red",
    label="After first tree"
)

plt.xlabel("X")
plt.ylabel("y")
plt.title("Gradient Boosting: First Tree")
plt.legend()
plt.show()

plt.figure(figsize=(14, 6))
plot_tree(tree, filled=True)
plt.show()