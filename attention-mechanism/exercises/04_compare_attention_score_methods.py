import numpy as np
rng = np.random.default_rng(21)
query = rng.normal(size=4)
keys = rng.normal(size=(5, 4))
dot_scores = keys @ query / np.sqrt(query.size)
Wq = rng.normal(scale=0.4, size=(4, 6))
Wk = rng.normal(scale=0.4, size=(4, 6))
v = rng.normal(scale=0.4, size=6)
additive_scores = np.tanh(keys @ Wk + query @ Wq) @ v
def softmax(x):
    e = np.exp(x - np.max(x))
    return e / e.sum()
print("Dot-product weights:", np.round(softmax(dot_scores), 3))
print("Additive weights:", np.round(softmax(additive_scores), 3))
