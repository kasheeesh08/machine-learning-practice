
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_csv(
    "17-binning-and-binarization/train.csv",
    usecols=["Age", "Fare", "Survived"]
)

# Remove missing values
df.dropna(inplace=True)

# Separate features and target
X = df.iloc[:, 1:]
y = df.iloc[:, 0]

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Decision Tree Classifier
clf = DecisionTreeClassifier()
clf.fit(X_train, y_train)

# Make predictions
y_pred = clf.predict(X_test)

# Calculate accuracy
print("Test Accuracy:", accuracy_score(y_test, y_pred))

# Perform 10-fold cross-validation
scores = cross_val_score(
    DecisionTreeClassifier(), X, y, cv=10, scoring="accuracy"
)

print("Cross-validation scores:", scores)
print("Mean Cross-validation Accuracy:", np.mean(scores))
