
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score

# Generate data
np.random.seed(42)

X = 6 * np.random.rand(200, 1) - 3
y = 0.8 * X**2 + 0.9 * X + 2 + np.random.randn(200, 1)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=2
)

def polynomial_regression(degree):

    model = Pipeline([
        ("poly_features", PolynomialFeatures(
            degree=degree, include_bias=False
        )),
        ("std_scaler", StandardScaler()),
        ("lin_reg", LinearRegression())
    ])

    model.fit(X_train, y_train)

    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)

    print(f"\nDegree: {degree}")
    print("Training R2:", r2_score(y_train, train_pred))
    print("Testing R2:", r2_score(y_test, test_pred))

    X_new = np.linspace(-3, 3, 200).reshape(-1, 1)
    y_new = model.predict(X_new)

    plt.plot(X_new, y_new, label=f"Degree {degree}")

# Compare different degrees
plt.figure(figsize=(10, 6))
plt.scatter(X_train, y_train, label="Training data")
plt.scatter(X_test, y_test, label="Testing data")

for degree in [1, 2, 5, 15, 50, 350]:
    polynomial_regression(degree)

plt.xlabel("X")
plt.ylabel("y")
plt.title("Polynomial Regression: Different Degrees")
plt.ylim(0, 10)
plt.legend()
plt.show()
