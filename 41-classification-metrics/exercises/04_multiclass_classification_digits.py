from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

data = load_digits()

X, y = data.data, data.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=2,
    stratify=y
)

model = LogisticRegression(max_iter=5000)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, predictions))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

print("\nWeighted Precision:")
print(precision_score(y_test, predictions, average="weighted"))

print("\nWeighted Recall:")
print(recall_score(y_test, predictions, average="weighted"))

print("\nWeighted F1:")
print(f1_score(y_test, predictions, average="weighted"))

print("\nClassification Report:")
print(classification_report(y_test, predictions))