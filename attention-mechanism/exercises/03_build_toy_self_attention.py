import numpy as np
rng = np.random.default_rng(7)
tokens = ["cats", "chase", "mice"]
X = rng.normal(size=(len(tokens), 4))
Wq = rng.normal(scale=0.5, size=(4, 3))
Wk = rng.normal(scale=0.5, size=(4, 3))
Wv = rng.normal(scale=0.5, size=(4, 3))
Q, K, V = X @ Wq, X @ Wk, X @ Wv
scores = Q @ K.T / np.sqrt(K.shape[-1])
scores -= scores.max(axis=-1, keepdims=True)
weights = np.exp(scores)
weights /= weights.sum(axis=-1, keepdims=True)
context = weights @ V
print("Tokens:", tokens)
print("Self-attention weights:\n", np.round(weights, 3))
print("Context vectors:\n", np.round(context, 3))
