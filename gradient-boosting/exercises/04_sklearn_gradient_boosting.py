import numpy as np
import matplotlib.pyplot as plt

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

np.random.seed(42)

X = np.random.rand(500, 1) - 0.5
y = 3 * X[:, 0] ** 2 + 0.05 * np.random.randn(500)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = GradientBoostingRegressor(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=2,
    random_state=42
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("MSE:", mean_squared_error(y_test, predictions))
print("R2 Score:", r2_score(y_test, predictions))

X_plot = np.linspace(-0.5, 0.5, 500).reshape(-1, 1)
y_plot = model.predict(X_plot)

plt.scatter(X_train[:, 0], y_train, label="Training data")
plt.scatter(X_test[:, 0], y_test, label="Test data")
plt.plot(
    X_plot[:, 0],
    y_plot,
    color="red",
    label="Gradient Boosting"
)

plt.xlabel("X")
plt.ylabel("y")
plt.title("Scikit-learn Gradient Boosting Regressor")
plt.legend()
plt.show()