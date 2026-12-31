import numpy as np
rng = np.random.default_rng(42)
q = rng.normal(size=(1, 4))
k = rng.normal(size=(5, 4))
v = rng.normal(size=(5, 3))
scores = q @ k.T / np.sqrt(k.shape[1])
weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
weights /= weights.sum(axis=-1, keepdims=True)
output = weights @ v
print("Scores:", np.round(scores, 3))
print("Attention weights:", np.round(weights, 3))
print("Weights sum:", weights.sum())
print("Attention output:", np.round(output, 3))
