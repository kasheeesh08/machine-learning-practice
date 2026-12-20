import pandas as pd

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

data = load_iris()
X, y = data.data, data.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=1,
    stratify=y
)

models = {
    "Logistic Regression": LogisticRegression(max_iter=10000),
    "Decision Tree": DecisionTreeClassifier(random_state=42)
}

for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print(f"\n{'=' * 45}")
    print(name)
    print("=" * 45)

    print("Accuracy:", accuracy_score(y_test, predictions))

    cm = confusion_matrix(y_test, predictions)
    print("\nConfusion Matrix:")
    print(pd.DataFrame(
        cm,
        index=data.target_names,
        columns=data.target_names
    ))

    print("\nPrecision per class:")
    print(precision_score(y_test, predictions, average=None))

    print("\nRecall per class:")
    print(recall_score(y_test, predictions, average=None))

    print("\nWeighted F1:")
    print(f1_score(y_test, predictions, average="weighted"))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        target_names=data.target_names
    ))