
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import SGDRegressor
from sklearn.metrics import r2_score

# Generate data
np.random.seed(42)

X = 6 * np.random.rand(200, 1) - 3
y = 0.8 * X**2 + 0.9 * X + 2 + np.random.randn(200, 1)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=2
)

# Polynomial transformation
poly = PolynomialFeatures(degree=2)

X_train_trans = poly.fit_transform(X_train)
X_test_trans = poly.transform(X_test)

# Train using Stochastic Gradient Descent
sgd = SGDRegressor(
    max_iter=1000,
    tol=1e-4,
    random_state=42
)

sgd.fit(X_train_trans, y_train.ravel())

# Evaluate
y_pred = sgd.predict(X_test_trans)

print("SGD Polynomial Regression R2:", r2_score(y_test, y_pred))

# Predict smooth curve
X_new = np.linspace(-2.9, 2.8, 200).reshape(-1, 1)
X_new_poly = poly.transform(X_new)

y_new = sgd.predict(X_new_poly)

plt.scatter(X_train, y_train, label="Training data")
plt.scatter(X_test, y_test, label="Testing data")

plt.plot(
    X_new,
    y_new,
    color="red",
    linewidth=2,
    label=f"SGD Predictions (R2={r2_score(y_test, y_pred):.2f})"
)

plt.xlabel("X")
plt.ylabel("y")
plt.title("Polynomial Regression using SGD")
plt.legend()
plt.show()
