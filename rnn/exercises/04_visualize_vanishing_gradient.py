"""Illustrate how repeated multiplication by a small derivative shrinks gradients."""
import numpy as np
import matplotlib.pyplot as plt

steps = np.arange(0, 31)
for factor in [0.5, 0.8, 1.0]:
    plt.plot(steps, factor ** steps, marker=".", label=f"per-step factor={factor}")
plt.title("Simplified vanishing-gradient illustration")
plt.xlabel("Number of recurrent steps")
plt.ylabel("Relative gradient magnitude")
plt.yscale("log")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()
print("This is a simplified illustration; real RNN gradients depend on weights and activations.")
