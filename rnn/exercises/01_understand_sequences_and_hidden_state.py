"""A tiny NumPy demonstration of a recurrent hidden state."""
import numpy as np

rng = np.random.default_rng(42)
inputs = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.5, -0.5]])
Wx = rng.normal(0, 0.4, size=(2, 3))
Wh = rng.normal(0, 0.4, size=(3, 3))
h = np.zeros(3)

for t, x_t in enumerate(inputs, start=1):
    h = np.tanh(x_t @ Wx + h @ Wh)
    print(f"Hidden state after time step {t}: {np.round(h, 3)}")
