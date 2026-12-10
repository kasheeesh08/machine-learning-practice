
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import Binarizer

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

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Apply binarization to family feature
trf = ColumnTransformer(
    [
        ("bin", Binarizer(copy=False), ["family"])
    ],
    remainder="passthrough"
)

X_train_trf = trf.fit_transform(X_train)
X_test_trf = trf.transform(X_test)

# Display transformed data
print("Transformed training data:")
print(pd.DataFrame(
    X_train_trf,
    columns=["family", "Age", "Fare"]
).head())

# Train Decision Tree using transformed data
clf = DecisionTreeClassifier()
clf.fit(X_train_trf, y_train)

# Make predictions
y_pred = clf.predict(X_test_trf)

print("\nTest Accuracy after binarization:")
print(accuracy_score(y_test, y_pred))

# Cross-validation on binarized features
X_trf = trf.fit_transform(X)

scores = cross_val_score(
    DecisionTreeClassifier(),
    X_trf,
    y,
    cv=10,
    scoring="accuracy"
)

print("\nMean Cross-validation Accuracy:")
print(np.mean(scores))
