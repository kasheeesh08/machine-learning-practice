
import numpy as np
import pandas as pd

from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LogisticRegression

# Load the required columns from the Titanic dataset
df = pd.read_csv(
    "29-feature-construction-and-feature-splitting/train.csv"
)[["Age", "Pclass", "SibSp", "Parch", "Survived"]]

# Display the first five records
print("First five records:")
print(df.head())

# Remove rows containing missing values
df.dropna(inplace=True)

print("\nDataset after removing missing values:")
print(df.head())
print("\nDataset shape:", df.shape)

# Separate features and target
X = df.iloc[:, 0:4]
y = df.iloc[:, -1]

print("\nInput features:")
print(X.head())

print("\nTarget variable:")
print(y.head())

# Establish baseline accuracy using Logistic Regression
scores = cross_val_score(
    LogisticRegression(),
    X,
    y,
    scoring="accuracy",
    cv=20
)

print("\nCross-validation accuracy scores:")
print(scores)

print("\nMean baseline accuracy:", np.mean(scores))