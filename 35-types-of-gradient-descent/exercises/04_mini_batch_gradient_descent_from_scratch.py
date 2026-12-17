
import numpy as np
import random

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


# Custom Mini-Batch Gradient Descent
class MBGDRegressor:

    def __init__(self, batch_size, learning_rate=0.01, epochs=100):

        self.coef_ = None
        self.intercept_ = None
        self.lr = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size

    def fit(self, X_train, y_train):

        self.intercept_ = 0
        self.coef_ = np.ones(X_train.shape[1])

        for epoch in range(self.epochs):

            # Shuffle and divide data into batches
            indices = list(range(X_train.shape[0]))
            random.shuffle(indices)

            for start in range(
                0, X_train.shape[0], self.batch_size
            ):

                idx = indices[start:start + self.batch_size]

                X_batch = X_train[idx]
                y_batch = y_train[idx]

                # Predictions for the batch
                y_hat = (
                    np.dot(X_batch, self.coef_)
                    + self.intercept_
                )

                # Calculate average gradients
                errors = y_batch - y_hat

                intercept_der = -2 * np.mean(errors)

                coef_der = (
                    -2 * np.dot(errors, X_batch)
                    / len(idx)
                )

                # Update parameters
                self.intercept_ -= self.lr * intercept_der
                self.coef_ -= self.lr * coef_der

        print("\nMini-Batch GD training completed.")
        print("Intercept:", self.intercept_)
        print("Coefficients:", self.coef_)

    def predict(self, X_test):
        return np.dot(X_test, self.coef_) + self.intercept_


# Train custom Mini-Batch model
random.seed(42)

batch_size = 35

mbr = MBGDRegressor(
    batch_size=batch_size,
    learning_rate=0.01,
    epochs=100
)

mbr.fit(X_train, y_train)

y_pred = mbr.predict(X_test)

print("Custom Mini-Batch GD R2:", r2_score(y_test, y_pred))


# Scikit-learn partial_fit implementation
sgd = SklearnSGDRegressor(
    learning_rate="constant",
    eta0=0.01,
    random_state=42
)

batch_size = 35

for epoch in range(100):

    indices = list(range(X_train.shape[0]))
    random.shuffle(indices)

    for start in range(0, X_train.shape[0], batch_size):

        idx = indices[start:start + batch_size]

        sgd.partial_fit(X_train[idx], y_train[idx])


sklearn_pred = sgd.predict(X_test)

print(
    "\nScikit-learn Mini-Batch style R2:",
    r2_score(y_test, sklearn_pred)
)
