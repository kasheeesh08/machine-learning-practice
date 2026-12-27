"""Compare default, grid-search and randomized-search model selection."""
from scipy.stats import randint
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (
    GridSearchCV, RandomizedSearchCV, StratifiedKFold, cross_val_score,
    train_test_split
)
from sklearn.metrics import accuracy_score

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
base = RandomForestClassifier(random_state=42)
base_scores = cross_val_score(base, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=-1)

param_grid = {
    "n_estimators": [100, 200],
    "max_depth": [None, 6, 12],
    "min_samples_leaf": [1, 2, 4]
}
grid = GridSearchCV(
    RandomForestClassifier(random_state=42), param_grid,
    cv=cv, scoring="accuracy", n_jobs=-1
).fit(X_train, y_train)

randomized = RandomizedSearchCV(
    RandomForestClassifier(random_state=42),
    {
        "n_estimators": randint(80, 301),
        "max_depth": [None, 4, 6, 8, 12, 16],
        "min_samples_leaf": randint(1, 6),
        "max_features": ["sqrt", "log2", None]
    },
    n_iter=20, cv=cv, scoring="accuracy", random_state=42, n_jobs=-1
).fit(X_train, y_train)

models = {
    "Default Random Forest": base.fit(X_train, y_train),
    "GridSearchCV": grid.best_estimator_,
    "RandomizedSearchCV": randomized.best_estimator_
}
print(f"Default mean CV accuracy: {base_scores.mean():.4f}")
print(f"Grid best mean CV accuracy: {grid.best_score_:.4f}")
print(f"Randomized best mean CV accuracy: {randomized.best_score_:.4f}")
print("\nHeld-out test results (test set used only for final evaluation):")
for name, model in models.items():
    print(f"{name}: {accuracy_score(y_test, model.predict(X_test)):.4f}")
