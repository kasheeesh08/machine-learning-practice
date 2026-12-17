
import numpy as np

from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score


# Generate dataset
X, y = make_regression(
    n_samples=100,
    n_features=1,
    n_informative=1,
    n_targets=1,
    noise=20,
    random_state=13
)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=2
)

# Reference model using Scikit-learn
lr = LinearRegression()
lr.fit(X_train, y_train)

sklearn_pred = lr.predict(X_test)

print("Scikit-learn slope:", lr.coef_[0])
print("Scikit-learn intercept:", lr.intercept_)
print("Scikit-learn R2:", r2_score(y_test, sklearn_pred))


# Custom Gradient Descent Regressor
class GDRegressor:

    def __init__(self, learning_rate, epochs):
        self.m = 100
        self.b = -120
        self.lr = learning_rate
        self.epochs = epochs

    def fit(self, X, y):

        X = X.ravel()

        for i in range(self.epochs):

            # Calculate gradients
            loss_slope_b = -2 * np.sum(
                y - self.m * X - self.b
            )

            loss_slope_m = -2 * np.sum(
                (y - self.m * X - self.b) * X
            )

            # Update parameters
            self.b = self.b - (
                self.lr * loss_slope_b
            )

            self.m = self.m - (
                self.lr * loss_slope_m
            )

        print("\nCustom model training completed.")
        print("Custom slope:", self.m)
        print("Custom intercept:", self.b)

    def predict(self, X):
        return self.m * X + self.b


# Train custom model
gd = GDRegressor(
    learning_rate=0.001,
    epochs=50
)

gd.fit(X_train, y_train)

# Predict test values
y_pred = gd.predict(X_test)

# Evaluate custom model
print("\nCustom model R2:", r2_score(y_test, y_pred))
