import numpy as np
import matplotlib.pyplot as plt
tokens = ["The", "movie", "was", "surprisingly", "good"]
scores = np.array([0.2, 0.8, 0.1, 1.4, 1.1])
weights = np.exp(scores - scores.max())
weights /= weights.sum()
plt.bar(tokens, weights)
plt.title("Example attention weights")
plt.xlabel("Input token")
plt.ylabel("Attention weight")
plt.tight_layout()
plt.show()
print(dict(zip(tokens, np.round(weights, 3))))
