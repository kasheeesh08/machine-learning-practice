"""Train a binary perceptron using NumPy only."""
import numpy as np

rng = np.random.default_rng(42)
X = rng.normal(size=(200, 2))
y = (X[:, 0] + 0.8 * X[:, 1] > 0).astype(int)

weights = np.zeros(X.shape[1])
bias = 0.0
learning_rate = 0.1

for epoch in range(30):
    errors = 0
    for xi, target in zip(X, y):
        prediction = int(np.dot(xi, weights) + bias >= 0)
        update = learning_rate * (target - prediction)
        weights += update * xi
        bias += update
        errors += int(update != 0)
    if epoch % 5 == 0:
        print(f"Epoch {epoch:02d} | mistakes: {errors}")

predictions = (X @ weights + bias >= 0).astype(int)
print("Final accuracy:", round(np.mean(predictions == y), 4))
print("Weights:", weights, "Bias:", bias)
