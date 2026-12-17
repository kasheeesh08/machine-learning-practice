
import numpy as np

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Load Diabetes dataset
X, y = load_diabetes(return_X_y=True)

print("Input shape:", X.shape)
print("Target shape:", y.shape)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=2
)

print("\nTraining shape:", X_train.shape)
print("Testing shape:", X_test.shape)

# Train Scikit-learn model
reg = LinearRegression()
reg.fit(X_train, y_train)

# Predict
y_pred = reg.predict(X_test)

# Evaluate
print("\nR2 Score:", r2_score(y_test, y_pred))

# Display model parameters
print("\nCoefficients:")
print(reg.coef_)

print("\nIntercept:")
print(reg.intercept_)
