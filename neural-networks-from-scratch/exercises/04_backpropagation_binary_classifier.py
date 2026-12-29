"""Train a one-hidden-layer neural network using NumPy backpropagation."""
import numpy as np

rng = np.random.default_rng(42)
X = rng.normal(size=(300, 2))
y = ((X[:, 0] ** 2 + X[:, 1] ** 2) < 1.2).astype(float).reshape(-1, 1)

n_features, n_hidden, n_outputs = 2, 8, 1
W1 = rng.normal(0, 0.5, (n_features, n_hidden))
b1 = np.zeros((1, n_hidden))
W2 = rng.normal(0, 0.5, (n_hidden, n_outputs))
b2 = np.zeros((1, n_outputs))
learning_rate = 0.1
epochs = 2000
m = len(X)

def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))

for epoch in range(epochs):
    # Forward propagation
    z1 = X @ W1 + b1
    a1 = np.maximum(0, z1)
    z2 = a1 @ W2 + b2
    a2 = sigmoid(z2)

    # Binary cross-entropy and gradients
    eps = 1e-12
    loss = -np.mean(y * np.log(a2 + eps) + (1 - y) * np.log(1 - a2 + eps))
    dz2 = (a2 - y) / m
    dW2 = a1.T @ dz2
    db2 = np.sum(dz2, axis=0, keepdims=True)
    da1 = dz2 @ W2.T
    dz1 = da1 * (z1 > 0)
    dW1 = X.T @ dz1
    db1 = np.sum(dz1, axis=0, keepdims=True)

    # Gradient-descent update
    W2 -= learning_rate * dW2
    b2 -= learning_rate * db2
    W1 -= learning_rate * dW1
    b1 -= learning_rate * db1

    if epoch % 400 == 0:
        print(f"Epoch {epoch:4d} | loss: {loss:.4f}")

final_probabilities = sigmoid(np.maximum(0, X @ W1 + b1) @ W2 + b2)
final_predictions = (final_probabilities >= 0.5).astype(int)
print("Final accuracy:", round(float(np.mean(final_predictions == y)), 4))
