
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import r2_score

# Generate data
np.random.seed(42)

X = 6 * np.random.rand(200, 1) - 3
y = 0.8 * X**2 + 0.9 * X + 2 + np.random.randn(200, 1)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=2
)

# Transform original feature into polynomial features
poly = PolynomialFeatures(degree=2, include_bias=True)

X_train_trans = poly.fit_transform(X_train)
X_test_trans = poly.transform(X_test)

print("Original features:", X_train[0])
print("Transformed features:", X_train_trans[0])
print("Feature names:", poly.get_feature_names_out())

# Train Linear Regression on transformed features
lr = LinearRegression()
lr.fit(X_train_trans, y_train)

# Predict
y_pred = lr.predict(X_test_trans)

print("\nR2 Score:", r2_score(y_test, y_pred))
print("Coefficients:", lr.coef_)
print("Intercept:", lr.intercept_)

# Generate smooth curve for visualization
X_new = np.linspace(-3, 3, 200).reshape(-1, 1)
X_new_poly = poly.transform(X_new)

y_new = lr.predict(X_new_poly)

plt.scatter(X_train, y_train, label="Training data")
plt.scatter(X_test, y_test, label="Testing data")
plt.plot(X_new, y_new, color="red", label="Polynomial Regression")

plt.xlabel("X")
plt.ylabel("y")
plt.title("Degree-2 Polynomial Regression")
plt.legend()
plt.show()
