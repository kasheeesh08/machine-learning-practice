
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_regression
from sklearn.linear_model import LinearRegression

# Generate dataset
X, y = make_regression(
    n_samples=100,
    n_features=1,
    n_informative=1,
    n_targets=1,
    noise=20,
    random_state=13
)

# OLS reference model
reg = LinearRegression()
reg.fit(X, y)

print("OLS slope:", reg.coef_[0])
print("OLS intercept:", reg.intercept_)

# Keep slope fixed
m = 27.82
b = -150
lr = 0.001
epochs = 30

all_b = []
all_cost = []

# Gradient descent
for i in range(epochs):

    slope = -2 * np.sum(
        y - (m * X.ravel()) - b
    )

    cost = np.sum(
        (y - m * X.ravel() - b) ** 2
    )

    b = b - (lr * slope)

    all_b.append(b)
    all_cost.append(cost)

    print(f"Epoch {i + 1}: b = {b:.4f}, cost = {cost:.4f}")

# Visualize the intercept updates
plt.figure(figsize=(9, 5))

plt.scatter(X, y, label="Actual data")
x_line = np.linspace(X.min(), X.max(), 100)

for i in [0, 4, 9, 19, 29]:
    plt.plot(
        x_line,
        m * x_line + all_b[i],
        label=f"Epoch {i + 1}"
    )

plt.xlabel("X")
plt.ylabel("y")
plt.title("Gradient Descent: Optimizing Intercept")
plt.legend()
plt.show()

# Plot cost over epochs
plt.figure(figsize=(8, 5))
plt.plot(range(1, epochs + 1), all_cost, marker="o")
plt.xlabel("Epoch")
plt.ylabel("Cost")
plt.title("Cost Reduction Over Epochs")
plt.show()

# Plot intercept updates
plt.figure(figsize=(8, 5))
plt.plot(range(1, epochs + 1), all_b, marker="o")
plt.xlabel("Epoch")
plt.ylabel("Intercept (b)")
plt.title("Intercept Updates")
plt.show()
