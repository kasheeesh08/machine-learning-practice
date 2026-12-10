
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_csv(
    "17-binning-and-binarization/train.csv"
)[["Age", "Fare", "SibSp", "Parch", "Survived"]]

# Remove missing values
df.dropna(inplace=True)

# Create family feature
df["family"] = df["SibSp"] + df["Parch"]

# Remove original columns
df.drop(columns=["SibSp", "Parch"], inplace=True)

# Separate features and target
X = df.drop(columns=["Survived"])
y = df["Survived"]

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Decision Tree without binarization
clf = DecisionTreeClassifier()
clf.fit(X_train, y_train)

# Make predictions
y_pred = clf.predict(X_test)

print("Test Accuracy:", accuracy_score(y_test, y_pred))

# 10-fold cross-validation
scores = cross_val_score(
    DecisionTreeClassifier(), X, y, cv=10, scoring="accuracy"
)

print("Cross-validation scores:", scores)
print("Mean Cross-validation Accuracy:", np.mean(scores))
