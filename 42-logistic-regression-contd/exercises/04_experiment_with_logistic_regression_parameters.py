import pandas as pd

from sklearn.datasets import make_blobs
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

X, y = make_blobs(
    n_samples=500,
    n_features=2,
    centers=3,
    random_state=2
)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

experiments = [
    {"C": 0.01, "solver": "lbfgs"},
    {"C": 0.1, "solver": "lbfgs"},
    {"C": 1, "solver": "lbfgs"},
    {"C": 10, "solver": "lbfgs"},
    {"C": 100, "solver": "lbfgs"},
    {"C": 1, "solver": "newton-cg"},
    {"C": 1, "solver": "sag"},
]

results = []

for experiment in experiments:

    model = LogisticRegression(
        C=experiment["C"],
        solver=experiment["solver"],
        max_iter=5000
    )

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    results.append({
        "C": experiment["C"],
        "Solver": experiment["solver"],
        "Accuracy": accuracy_score(y_test, predictions)
    })

print(pd.DataFrame(results).to_string(index=False))