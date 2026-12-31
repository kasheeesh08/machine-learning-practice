"""Numerical walkthrough of the GRU update and reset gates."""
import numpy as np

rng = np.random.default_rng(11)
x = np.array([0.4, -0.3])
h_prev = np.array([0.2, -0.1, 0.3])

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

combined = np.concatenate([h_prev, x])
Wz = rng.normal(0, 0.3, (3, 5))
Wr = rng.normal(0, 0.3, (3, 5))
Wh = rng.normal(0, 0.3, (3, 5))

update_gate = sigmoid(Wz @ combined)
reset_gate = sigmoid(Wr @ combined)
candidate_input = np.concatenate([reset_gate * h_prev, x])
candidate = np.tanh(Wh @ candidate_input)
h = (1 - update_gate) * h_prev + update_gate * candidate

print("Update gate:", np.round(update_gate, 3))
print("Reset gate: ", np.round(reset_gate, 3))
print("Candidate:  ", np.round(candidate, 3))
print("New hidden state:", np.round(h, 3))
