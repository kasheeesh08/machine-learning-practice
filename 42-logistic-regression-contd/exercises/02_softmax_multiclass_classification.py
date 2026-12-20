import numpy as np
import pandas as pd

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

data = load_iris()

# Original notebook uses sepal_length and petal_length
X = data.data[:, [0, 2]]
y = data.target

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=2
)

model = LogisticRegression(
    solver="lbfgs",
    max_iter=10000
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, predictions))

print("\nConfusion Matrix:")
print(pd.DataFrame(
    confusion_matrix(y_test, predictions),
    index=data.target_names,
    columns=data.target_names
))

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    target_names=data.target_names
))

# Probability prediction for one new observation
query = np.array([[3.4, 2.7]])

probabilities = model.predict_proba(query)
predicted_class = model.predict(query)

print("\nClass probabilities:")
for name, probability in zip(data.target_names, probabilities[0]):
    print(f"{name}: {probability:.4f}")

print("\nPredicted class:", data.target_names[predicted_class[0]])