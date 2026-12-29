"""Implement forward propagation for a small binary neural network."""
import numpy as np

rng = np.random.default_rng(7)
X = rng.normal(size=(5, 3))  # 5 samples, 3 input features
W1 = rng.normal(scale=0.5, size=(3, 4))
b1 = np.zeros((1, 4))
W2 = rng.normal(scale=0.5, size=(4, 1))
b2 = np.zeros((1, 1))
y = np.array([[1], [0], [1], [0], [1]])

relu = lambda z: np.maximum(0, z)
sigmoid = lambda z: 1 / (1 + np.exp(-np.clip(z, -500, 500)))

z1 = X @ W1 + b1
a1 = relu(z1)
z2 = a1 @ W2 + b2
probabilities = sigmoid(z2)

eps = 1e-12
loss = -np.mean(y * np.log(probabilities + eps) + (1 - y) * np.log(1 - probabilities + eps))
predictions = (probabilities >= 0.5).astype(int)

print("Output probabilities:\n", probabilities.round(3))
print("Binary cross-entropy loss:", round(float(loss), 4))
print("Predictions:\n", predictions.ravel())
