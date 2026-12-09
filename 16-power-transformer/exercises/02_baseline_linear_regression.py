
import pandas as pd

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Load dataset
df = pd.read_csv("16-power-transformer/concrete_data.csv")

# Separate features and target
X = df.drop(columns=["Strength"])
y = df.iloc[:, -1]

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Linear Regression without transformation
lr = LinearRegression()
lr.fit(X_train, y_train)

# Predict on test data
y_pred = lr.predict(X_test)

# Evaluate using R2 score
print("Test R2 Score:", r2_score(y_test, y_pred))

# Evaluate using cross-validation
lr = LinearRegression()
scores = cross_val_score(lr, X, y, scoring="r2")

print("Cross-validation R2 scores:", scores)
print("Mean Cross-validation R2 Score:", scores.mean())
