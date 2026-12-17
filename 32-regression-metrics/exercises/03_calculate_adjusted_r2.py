
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Load dataset
df = pd.read_csv(
    "32-regression-metrics/placement.csv"
)

X = df.iloc[:, 0:1]
y = df.iloc[:, -1]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=2
)

# Train model
lr = LinearRegression()
lr.fit(X_train, y_train)

# Predict
y_pred = lr.predict(X_test)

# Calculate R2
r2 = r2_score(y_test, y_pred)

# Calculate adjusted R2
n = X_test.shape[0]
k = X_test.shape[1]

adjusted_r2 = 1 - (
    (1 - r2) * (n - 1) / (n - k - 1)
)

print("R2 Score:", r2)
print("Adjusted R2 Score:", adjusted_r2)
print("Number of observations:", n)
print("Number of features:", k)
