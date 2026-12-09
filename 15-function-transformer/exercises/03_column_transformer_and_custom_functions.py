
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
from sklearn.compose import ColumnTransformer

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

# --------------------------------------------------
# PART 1: Apply Log Transformation only to Fare
# --------------------------------------------------

trf = ColumnTransformer(
    transformers=[
        ("log", FunctionTransformer(np.log1p), ["Fare"])
    ],
    remainder="passthrough"
)

X_train_transformed = trf.fit_transform(X_train)
X_test_transformed = trf.transform(X_test)

print("Original Training Shape:", X_train.shape)
print("Transformed Training Shape:", X_train_transformed.shape)

# Compare model performance
clf = LogisticRegression(max_iter=1000)
clf2 = DecisionTreeClassifier(random_state=42)

clf.fit(X_train_transformed, y_train)
clf2.fit(X_train_transformed, y_train)

y_pred = clf.predict(X_test_transformed)
y_pred2 = clf2.predict(X_test_transformed)

print("\nAccuracy after transforming Fare:")
print("Logistic Regression:", accuracy_score(y_test, y_pred))
print("Decision Tree:", accuracy_score(y_test, y_pred2))

# Cross-validation comparison
print("\n10-Fold Cross-Validation Accuracy:")

print(
    "Logistic Regression:",
    np.mean(
        cross_val_score(
            clf,
            trf.fit_transform(X),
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
            clf2,
            trf.fit_transform(X),
            y,
            scoring="accuracy",
            cv=10
        )
    )
)

# --------------------------------------------------
# PART 2: Experiment with a custom transformation
# --------------------------------------------------

def apply_transform(transform):
    # Apply the selected function only to Fare
    transformer = ColumnTransformer(
        transformers=[
            (
                "custom",
                FunctionTransformer(transform),
                ["Fare"]
            )
        ],
        remainder="passthrough"
    )

    X_transformed = transformer.fit_transform(X)

    # Evaluate Logistic Regression using cross-validation
    model = LogisticRegression(max_iter=1000)

    scores = cross_val_score(
        model,
        X_transformed,
        y,
        scoring="accuracy",
        cv=10
    )

    print("\nTransformation:", transform.__name__)
    print("Mean Cross-Validation Accuracy:", scores.mean())

    # Compare Fare distribution before and after transformation
    plt.figure(figsize=(14, 4))

    plt.subplot(121)
    stats.probplot(X["Fare"], dist="norm", plot=plt)
    plt.title("Fare Before Transformation")

    plt.subplot(122)
    stats.probplot(X_transformed[:, 0], dist="norm", plot=plt)
    plt.title(f"Fare After {transform.__name__} Transformation")

    plt.tight_layout()
    plt.show()


# Apply sine transformation as demonstrated in the notebook
apply_transform(np.sin)
