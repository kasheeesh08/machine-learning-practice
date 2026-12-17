
import numpy as np
import time

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import SGDRegressor as SklearnSGDRegressor
from sklearn.metrics import r2_score


# Load dataset
X, y = load_diabetes(return_X_y=True)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=2
)

# Linear Regression baseline
lr = LinearRegression()
lr.fit(X_train, y_train)

print("Linear Regression R2:", r2_score(
    y_test, lr.predict(X_test)
))


# Custom Stochastic Gradient Descent
class SGDRegressor:

    def __init__(self, learning_rate=0.01, epochs=100):
        self.coef_ = None
        self.intercept_ = None
        self.lr = learning_rate
        self.epochs = epochs

    def fit(self, X_train, y_train):

        self.intercept_ = 0
        self.coef_ = np.ones(X_train.shape[1])

        for epoch in range(self.epochs):

            for j in range(X_train.shape[0]):

                # Select one random observation
                idx = np.random.randint(0, X_train.shape[0])

                y_hat = (
                    np.dot(X_train[idx], self.coef_)
                    + self.intercept_
                )

                # Calculate gradients
                intercept_der = -2 * (y_train[idx] - y_hat)

                coef_der = (
                    -2 * (y_train[idx] - y_hat) * X_train[idx]
                )

                # Update parameters
                self.intercept_ -= self.lr * intercept_der
                self.coef_ -= self.lr * coef_der

        print("\nCustom SGD training completed.")
        print("Intercept:", self.intercept_)
        print("Coefficients:", self.coef_)

    def predict(self, X_test):
        return np.dot(X_test, self.coef_) + self.intercept_


# Train custom SGD model
np.random.seed(42)

sgd = SGDRegressor(
    learning_rate=0.01,
    epochs=40
)

start = time.time()
sgd.fit(X_train, y_train)
print("Custom SGD training time:", time.time() - start)

custom_pred = sgd.predict(X_test)

print("Custom SGD R2:", r2_score(y_test, custom_pred))


# Scikit-learn SGD implementation
sk_sgd = SklearnSGDRegressor(
    max_iter=100,
    learning_rate="constant",
    eta0=0.01,
    random_state=42
)

start = time.time()
sk_sgd.fit(X_train, y_train)
print("\nScikit-learn SGD training time:", time.time() - start)

sklearn_pred = sk_sgd.predict(X_test)

print("Scikit-learn SGD R2:", r2_score(y_test, sklearn_pred))
