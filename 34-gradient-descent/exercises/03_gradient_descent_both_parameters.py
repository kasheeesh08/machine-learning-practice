
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_regression

# Generate dataset
X, y = make_regression(
    n_samples=100,
    n_features=1,
    n_informative=1,
    n_targets=1,
    noise=20,
    random_state=13
)

X = X.ravel()

# Initial parameters from the original notebook
b = -520
m = 600

lr = 0.001
epochs = 30

all_b = []
all_m = []
all_cost = []

# Gradient descent
for i in range(epochs):

    slope_b = 0
    slope_m = 0
    cost = 0

    for j in range(len(X)):

        error = y[j] - (m * X[j]) - b

        slope_b += -2 * error
        slope_m += -2 * error * X[j]

        cost += error ** 2

    # Update both parameters
    b = b - (lr * slope_b)
    m = m - (lr * slope_m)

    all_b.append(b)
    all_m.append(m)
    all_cost.append(cost)

    print(
        f"Epoch {i + 1}: "
        f"m = {m:.4f}, b = {b:.4f}, cost = {cost:.4f}"
    )

# Visualize changing regression lines
plt.figure(figsize=(9, 5))
plt.scatter(X, y, label="Actual data")

x_line = np.linspace(X.min(), X.max(), 100)

for i in [0, 4, 9, 19, 29]:
    plt.plot(
        x_line,
        all_m[i] * x_line + all_b[i],
        label=f"Epoch {i + 1}"
    )

plt.title("Gradient Descent: Updating Both Parameters")
plt.xlabel("X")
plt.ylabel("y")
plt.legend()
plt.show()

# Cost over epochs
plt.figure(figsize=(8, 5))
plt.plot(range(1, epochs + 1), all_cost, marker="o")
plt.xlabel("Epoch")
plt.ylabel("Cost")
plt.title("Cost Over Epochs")
plt.show()

# Parameter movement
plt.figure(figsize=(8, 5))
plt.plot(all_m, all_b, marker="o")
plt.xlabel("Slope (m)")
plt.ylabel("Intercept (b)")
plt.title("Parameter Updates")
plt.show()
