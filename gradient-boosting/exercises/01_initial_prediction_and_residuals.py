import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

np.random.seed(42)

X = np.random.rand(100, 1) - 0.5
y = 3 * X[:, 0] ** 2 + 0.05 * np.random.randn(100)

df = pd.DataFrame({
    "X": X[:, 0],
    "y": y
})

# Initial prediction: mean of target
initial_prediction = y.mean()

df["prediction"] = initial_prediction

# Calculate residuals
df["residual"] = df["y"] - df["prediction"]

print("Initial prediction:", initial_prediction)
print(df.head())

plt.scatter(df["X"], df["y"], label="Actual values")
plt.axhline(
    initial_prediction,
    color="red",
    label="Initial prediction"
)
plt.xlabel("X")
plt.ylabel("y")
plt.title("Initial Prediction")
plt.legend()
plt.show()

plt.scatter(df["X"], df["residual"])
plt.axhline(0, color="red")
plt.title("Residuals after Initial Prediction")
plt.xlabel("X")
plt.ylabel("Residual")
plt.show()