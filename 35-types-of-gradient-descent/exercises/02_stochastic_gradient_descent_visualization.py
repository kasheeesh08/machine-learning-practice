
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_regression
from sklearn.linear_model import LinearRegression


# Generate synthetic regression data
X, y = make_regression(
    n_samples=100,
    n_features=1,
    n_informative=1,
    n_targets=1,
    noise=20,
    random_state=13
)

X = X.ravel()

# Reference Linear Regression model
lr = LinearRegression()
lr.fit(X.reshape(-1, 1), y)

print("OLS slope:", lr.coef_[0])
print("OLS intercept:", lr.intercept_)

# Initialize parameters
b = 150.0
m = -127.82

all_b = []
all_m = []
all_cost = []
all_lr = []

epochs = 1
t0, t1 = 5, 50

def learning_rate(t):
    return t0 / (t + t1)


# Stochastic Gradient Descent
np.random.seed(42)

for i in range(epochs):

    for j in range(len(X)):

        current_lr = learning_rate(i * len(X) + j)

        # Select one random observation
        idx = np.random.randint(len(X))

        error = y[idx] - (m * X[idx]) - b

        # Calculate gradients using this observation
        slope_b = -2 * error
        slope_m = -2 * error * X[idx]

        cost = error ** 2

        # Update parameters
        b -= current_lr * slope_b
        m -= current_lr * slope_m

        all_b.append(b)
        all_m.append(m)
        all_cost.append(cost)
        all_lr.append(current_lr)


print("\nFinal slope:", m)
print("Final intercept:", b)
print("Number of updates:", len(all_cost))


# Visualize regression line updates
x_line = np.linspace(X.min(), X.max(), 100)

plt.figure(figsize=(9, 5))
plt.scatter(X, y, label="Actual data")

for i in [0, 19, 49, 99]:
    plt.plot(
        x_line,
        all_m[i] * x_line + all_b[i],
        label=f"Update {i + 1}"
    )

plt.xlabel("X")
plt.ylabel("y")
plt.title("Stochastic Gradient Descent: Parameter Updates")
plt.legend()
plt.show()


# Cost across updates
plt.figure(figsize=(9, 5))
plt.plot(all_cost)
plt.xlabel("Update")
plt.ylabel("Squared Error")
plt.title("Stochastic Gradient Descent: Cost")
plt.show()


# Learning rate over updates
plt.figure(figsize=(9, 5))
plt.plot(all_lr)
plt.xlabel("Update")
plt.ylabel("Learning Rate")
plt.title("Learning Rate Decay")
plt.show()


# Contour plot and parameter path
m_arr = np.linspace(-150, 150, 10)
b_arr = np.linspace(-150, 150, 10)

mGrid, bGrid = np.meshgrid(m_arr, b_arr)

z_arr = np.zeros_like(mGrid)

for row in range(len(b_arr)):
    for col in range(len(m_arr)):
        z_arr[row, col] = np.sum(
            (y - m_arr[col] * X - b_arr[row]) ** 2
        )

plt.figure(figsize=(9, 6))

contours = plt.contourf(m_arr, b_arr, z_arr, levels=20)
plt.plot(all_m, all_b, marker=".", color="white", label="SGD path")

plt.colorbar(contours, label="Cost")
plt.xlabel("Slope (m)")
plt.ylabel("Intercept (b)")
plt.title("SGD Path on Cost Contours")
plt.legend()
plt.show()
