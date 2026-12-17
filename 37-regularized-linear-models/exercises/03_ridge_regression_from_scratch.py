import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from sklearn.linear_model import Ridge


class MeraRidge:

    def __init__(self, alpha=0.1):
        self.alpha = alpha
        self.coef_ = None
        self.intercept_ = None

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)

        X_with_bias = np.c_[np.ones(X.shape[0]), X]

        identity = np.eye(X_with_bias.shape[1])
        identity[0, 0] = 0

        regularized_matrix = (
            X_with_bias.T @ X_with_bias + self.alpha * identity
        )

        parameters = np.linalg.solve(
            regularized_matrix,
            X_with_bias.T @ y
        )

        self.intercept_ = parameters[0]
        self.coef_ = parameters[1:]

    def predict(self, X):
        return np.asarray(X) @ self.coef_ + self.intercept_


X, y = load_diabetes(return_X_y=True)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=4
)

model = MeraRidge(alpha=0.1)
model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("Custom Ridge R2:", r2_score(y_test, predictions))

sklearn_model = Ridge(alpha=0.1, solver="cholesky")
sklearn_model.fit(X_train, y_train)

print("Sklearn Ridge R2:", r2_score(
    y_test, sklearn_model.predict(X_test)
))
print("Custom coefficients:", model.coef_)
print("Sklearn coefficients:", sklearn_model.coef_)