
import numpy as np

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score


class MeraLR:

    def __init__(self):
        self.coef_ = None
        self.intercept_ = None

    def fit(self, X_train, y_train):

        # Add a column of ones for the intercept
        X_train = np.insert(
            X_train,
            0,
            1,
            axis=1
        )

        # Calculate coefficients using Normal Equation
        betas = (
            np.linalg.inv(X_train.T @ X_train)
            @ X_train.T
            @ y_train
        )

        self.intercept_ = betas[0]
        self.coef_ = betas[1:]

    def predict(self, X_test):

        y_pred = (
            X_test @ self.coef_
            + self.intercept_
        )

        return y_pred


# Load Diabetes dataset
X, y = load_diabetes(return_X_y=True)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=2
)

# Create and train custom model
lr = MeraLR()
lr.fit(X_train, y_train)

# Predict
y_pred = lr.predict(X_test)

# Evaluate
print("R2 Score:", r2_score(y_test, y_pred))

print("\nCoefficients:")
print(lr.coef_)

print("\nIntercept:")
print(lr.intercept_)
