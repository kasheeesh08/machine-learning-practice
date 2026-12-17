
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Generate curved data
np.random.seed(42)

X = 6 * np.random.rand(200, 1) - 3
y = 0.8 * X**2 + 0.9 * X + 2 + np.random.randn(200, 1)

# Visualize data
plt.scatter(X, y)
plt.xlabel("X")
plt.ylabel("y")
plt.title("Generated Nonlinear Dataset")
plt.show()

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=2
)

# Fit ordinary Linear Regression
lr = LinearRegression()
lr.fit(X_train, y_train)

# Predict
y_pred = lr.predict(X_test)

print("R2 Score:", r2_score(y_test, y_pred))
print("Coefficient:", lr.coef_)
print("Intercept:", lr.intercept_)

# Visualize the fitted straight line
plt.scatter(X, y, label="Actual data")

x_line = np.linspace(X.min(), X.max(), 200).reshape(-1, 1)

plt.plot(
    x_line,
    lr.predict(x_line),
    color="red",
    label="Linear Regression"
)

plt.xlabel("X")
plt.ylabel("y")
plt.title("Linear Regression on Nonlinear Data")
plt.legend()
plt.show()
