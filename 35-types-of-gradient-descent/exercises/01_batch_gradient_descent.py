
import numpy as np

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score


# Load Diabetes dataset
X, y = load_diabetes(return_X_y=True)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=2
)

print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)


# Scikit-learn baseline
lr = LinearRegression()
lr.fit(X_train, y_train)

baseline_pred = lr.predict(X_test)

print("\nScikit-learn R2:", r2_score(y_test, baseline_pred))


# Custom Batch Gradient Descent
class GDRegressor:

    def __init__(self, learning_rate=0.01, epochs=100):
        self.coef_ = None
        self.intercept_ = None
        self.lr = learning_rate
        self.epochs = epochs

    def fit(self, X_train, y_train):

        self.intercept_ = 0
        self.coef_ = np.ones(X_train.shape[1])

        for i in range(self.epochs):

            # Predictions for the complete training dataset
            y_hat = np.dot(X_train, self.coef_) + self.intercept_

            # Calculate gradients
            intercept_der = -2 * np.mean(y_train - y_hat)

            coef_der = (
                -2 * np.dot(y_train - y_hat, X_train)
                / X_train.shape[0]
            )

            # Update parameters
            self.intercept_ -= self.lr * intercept_der
            self.coef_ -= self.lr * coef_der

        print("\nBatch Gradient Descent training completed.")
        print("Intercept:", self.intercept_)
        print("Coefficients:", self.coef_)

    def predict(self, X_test):
        return np.dot(X_test, self.coef_) + self.intercept_


# Train custom model
gdr = GDRegressor(
    learning_rate=0.5,
    epochs=1000
)

gdr.fit(X_train, y_train)

# Predict and evaluate
y_pred = gdr.predict(X_test)

print("\nCustom Batch GD R2:", r2_score(y_test, y_pred))
