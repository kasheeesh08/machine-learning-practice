import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import make_circles
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.metrics import accuracy_score

X, y = make_circles(
    n_samples=500,
    factor=0.1,
    noise=0.35,
    random_state=42
)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Baseline model
baseline = AdaBoostClassifier(
    estimator=DecisionTreeClassifier(max_depth=1),
    random_state=42
)

scores = cross_val_score(
    baseline,
    X_train,
    y_train,
    cv=5,
    scoring="accuracy"
)

print("Baseline mean CV accuracy:", scores.mean())

# Hyperparameter search
param_grid = {
    "n_estimators": [10, 50, 100, 300],
    "learning_rate": [0.01, 0.1, 0.5, 1.0],
    "estimator__max_depth": [1, 2]
}

grid_search = GridSearchCV(
    estimator=AdaBoostClassifier(random_state=42),
    param_grid=param_grid,
    scoring="accuracy",
    cv=5,
    n_jobs=-1
)

grid_search.fit(X_train, y_train)

print("\nBest parameters:")
print(grid_search.best_params_)

print("\nBest cross-validation accuracy:")
print(grid_search.best_score_)

best_model = grid_search.best_estimator_
predictions = best_model.predict(X_test)

print("\nTest accuracy:", accuracy_score(y_test, predictions))

# Compare different learning rates
results = []

for rate in [0.01, 0.1, 0.5, 1.0]:
    model = AdaBoostClassifier(
        n_estimators=100,
        learning_rate=rate,
        random_state=42
    )

    model.fit(X_train, y_train)

    results.append({
        "Learning Rate": rate,
        "Test Accuracy": accuracy_score(
            y_test,
            model.predict(X_test)
        )
    })

print("\nLearning rate comparison:")
print(pd.DataFrame(results).to_string(index=False))