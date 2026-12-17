
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_regression
from sklearn.linear_model import LinearRegression

# Generate a small dataset
X, y = make_regression(
    n_samples=4,
    n_features=1,
    n_informative=1,
    n_targets=1,
    noise=80,
    random_state=13
)

# Fit Ordinary Least Squares for comparison
reg = LinearRegression()
reg.fit(X, y)

print("OLS slope:", reg.coef_[0])
print("OLS intercept:", reg.intercept_)

# Keep slope fixed and optimize intercept
m = 78.35
b = 100
lr = 0.1

# Store initial prediction
initial_pred = m * X.ravel() + b

plt.scatter(X, y, label="Actual data")
plt.plot(X, reg.predict(X), color="red", label="OLS")
plt.plot(X, initial_pred, color="green", label="Initial line")
plt.legend()
plt.title("Initial Regression Line")
plt.show()

# Perform three gradient descent updates
for iteration in range(3):

    loss_slope = -2 * np.sum(
        y - m * X.ravel() - b
    )

    step_size = loss_slope * lr

    b = b - step_size

    y_pred = m * X.ravel() + b

    print(f"\nIteration {iteration + 1}")
    print("Gradient:", loss_slope)
    print("Step size:", step_size)
    print("Updated intercept:", b)

    plt.scatter(X, y, label="Actual data")
    plt.plot(X, reg.predict(X), color="red", label="OLS")
    plt.plot(X, y_pred, color="green", label="Updated line")
    plt.title(f"Gradient Descent - Iteration {iteration + 1}")
    plt.legend()
    plt.show()
