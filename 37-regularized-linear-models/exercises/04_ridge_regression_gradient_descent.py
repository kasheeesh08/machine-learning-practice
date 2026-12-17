import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler


class MeraRidgeGD:

    def __init__(self, epochs=1000, learning_rate=0.01, alpha=0.1):
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.alpha = alpha
        self.coef_ = None
        self.intercept_ = None

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)

        n_samples, n_features = X.shape

        self.coef_ = np.zeros(n_features)
        self.intercept_ = 0.0

        for _ in range(self.epochs):
            predictions = X @ self.coef_ + self.intercept_
            errors = predictions - y

            dw = (2 / n_samples) * (X.T @ errors)
            dw += 2 * self.alpha * self.coef_ / n_samples

            db = (2 / n_samples) * np.sum(errors)

            self.coef_ -= self.learning_rate * dw
            self.intercept_ -= self.learning_rate * db

    def predict(self, X):
        return np.asarray(X) @ self.coef_ + self.intercept_


X, y = load_diabetes(return_X_y=True)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=4
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = MeraRidgeGD(
    epochs=5000,
    learning_rate=0.01,
    alpha=0.1
)

model.fit(X_train_scaled, y_train)

predictions = model.predict(X_test_scaled)

print("R2:", r2_score(y_test, predictions))
print("Coefficients:", model.coef_)
print("Intercept:", model.intercept_)