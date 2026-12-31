"""Numerical walkthrough of the LSTM gate equations for one time step."""
import numpy as np

rng = np.random.default_rng(7)
x = np.array([0.6, -0.2])
h_prev = np.array([0.1, 0.3, -0.1])
c_prev = np.array([0.2, -0.2, 0.1])

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

input_size, hidden_size = len(x), len(h_prev)
combined = np.concatenate([h_prev, x])
Wf = rng.normal(0, 0.3, (hidden_size, hidden_size + input_size))
Wi = rng.normal(0, 0.3, (hidden_size, hidden_size + input_size))
Wc = rng.normal(0, 0.3, (hidden_size, hidden_size + input_size))
Wo = rng.normal(0, 0.3, (hidden_size, hidden_size + input_size))

forget_gate = sigmoid(Wf @ combined)
input_gate = sigmoid(Wi @ combined)
candidate = np.tanh(Wc @ combined)
output_gate = sigmoid(Wo @ combined)

c = forget_gate * c_prev + input_gate * candidate
h = output_gate * np.tanh(c)

print("Forget gate:       ", np.round(forget_gate, 3))
print("Input gate:        ", np.round(input_gate, 3))
print("Candidate memory:  ", np.round(candidate, 3))
print("Output gate:       ", np.round(output_gate, 3))
print("New cell state:    ", np.round(c, 3))
print("New hidden state:  ", np.round(h, 3))
