
import numpy as np
import pandas as pd

from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LogisticRegression

# Load the required columns
df = pd.read_csv(
    "29-feature-construction-and-feature-splitting/train.csv"
)[["Age", "Pclass", "SibSp", "Parch", "Survived"]]

# Remove rows containing missing values
df.dropna(inplace=True)

# Separate features and target
X = df.iloc[:, 0:4].copy()
y = df.iloc[:, -1]

# Calculate baseline accuracy
baseline_accuracy = np.mean(
    cross_val_score(
        LogisticRegression(),
        X,
        y,
        scoring="accuracy",
        cv=20
    )
)

print("Baseline accuracy:", baseline_accuracy)

# Feature construction: Family Size
X["Family_size"] = X["SibSp"] + X["Parch"] + 1

print("\nDataset with Family_size:")
print(X.head())

# Create a function to categorize family size
def myfunc(num):
    if num == 1:
        # Alone
        return 0
    elif num > 1 and num <= 4:
        # Small family
        return 1
    else:
        # Large family
        return 2

# Feature construction: Family Type
X["Family_type"] = X["Family_size"].apply(myfunc)

print("\nDataset with Family_type:")
print(X.head())

# Remove original family-related columns
X.drop(
    columns=["SibSp", "Parch", "Family_size"],
    inplace=True
)

print("\nFinal constructed features:")
print(X.head())

# Calculate accuracy after feature construction
new_accuracy = np.mean(
    cross_val_score(
        LogisticRegression(),
        X,
        y,
        scoring="accuracy",
        cv=20
    )
)

print("\nAccuracy after feature construction:", new_accuracy)
print("Accuracy difference:", new_accuracy - baseline_accuracy)
