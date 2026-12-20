import pandas as pd

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

df = pd.read_csv(
    "43-random-forest/reference/heart.csv"
)

X = df.drop(columns="target")
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

models = {
    "Random Forest": RandomForestClassifier(random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    "SVC": SVC(),
    "Logistic Regression": LogisticRegression(max_iter=5000)
}

results = []

for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    cv_scores = cross_val_score(
        model,
        X,
        y,
        cv=5,
        scoring="accuracy"
    )

    results.append({
        "Model": name,
        "Test Accuracy": accuracy,
        "Mean CV Accuracy": cv_scores.mean()
    })

    print(f"\n{name}")
    print(classification_report(y_test, predictions))

print("\nMODEL COMPARISON")
print(pd.DataFrame(results).to_string(index=False))