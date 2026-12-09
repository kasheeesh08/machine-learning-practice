
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.stats as stats

from pathlib import Path
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import FunctionTransformer

# Locate project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load dataset
df = pd.read_csv(
    BASE_DIR / "train.csv",
    usecols=["Age", "Fare", "Survived"]
)

# Handle missing Age values
df["Age"] = df["Age"].fillna(df["Age"].mean())

# Separate features and target
X = df[["Age", "Fare"]]
y = df["Survived"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 1: Apply Log Transformation
trf = FunctionTransformer(func=np.log1p)

X_train_transformed = pd.DataFrame(
    trf.fit_transform(X_train),
    columns=X_train.columns,
    index=X_train.index
)

X_test_transformed = pd.DataFrame(
    trf.transform(X_test),
    columns=X_test.columns,
    index=X_test.index
)

print("Original Training Data:")
print(X_train.head())

print("\nLog Transformed Training Data:")
print(X_train_transformed.head())

# Step 2: Compare model performance after transformation
clf = LogisticRegression(max_iter=1000)
clf2 = DecisionTreeClassifier(random_state=42)

clf.fit(X_train_transformed, y_train)
clf2.fit(X_train_transformed, y_train)

y_pred = clf.predict(X_test_transformed)
y_pred1 = clf2.predict(X_test_transformed)

print("\nAccuracy after Log Transformation:")
print("Logistic Regression:", accuracy_score(y_test, y_pred))
print("Decision Tree:", accuracy_score(y_test, y_pred1))

# Step 3: Cross-validation
X_transformed = pd.DataFrame(
    trf.fit_transform(X),
    columns=X.columns,
    index=X.index
)

print("\n10-Fold Cross-Validation Accuracy:")

print(
    "Logistic Regression:",
    np.mean(
        cross_val_score(
            LogisticRegression(max_iter=1000),
            X_transformed,
            y,
            scoring="accuracy",
            cv=10
        )
    )
)

print(
    "Decision Tree:",
    np.mean(
        cross_val_score(
            DecisionTreeClassifier(random_state=42),
            X_transformed,
            y,
            scoring="accuracy",
            cv=10
        )
    )
)

# Step 4: Compare Fare distribution before and after transformation
plt.figure(figsize=(14, 4))

plt.subplot(121)
stats.probplot(X_train["Fare"], dist="norm", plot=plt)
plt.title("Fare Before Log Transformation")

plt.subplot(122)
stats.probplot(X_train_transformed["Fare"], dist="norm", plot=plt)
plt.title("Fare After Log Transformation")

plt.tight_layout()
plt.show()

# Step 5: Compare Age distribution before and after transformation
plt.figure(figsize=(14, 4))

plt.subplot(121)
stats.probplot(X_train["Age"], dist="norm", plot=plt)
plt.title("Age Before Log Transformation")

plt.subplot(122)
stats.probplot(X_train_transformed["Age"], dist="norm", plot=plt)
plt.title("Age After Log Transformation")

plt.tight_layout()
plt.show()
