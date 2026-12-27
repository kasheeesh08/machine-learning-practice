"""Tune a Random Forest with RandomizedSearchCV."""
from scipy.stats import randint
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.metrics import accuracy_score

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
param_distributions = {
    "n_estimators": randint(100, 401),
    "max_depth": [None, 4, 6, 8, 12, 16],
    "min_samples_split": randint(2, 11),
    "min_samples_leaf": randint(1, 6),
    "max_features": ["sqrt", "log2", None]
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
search = RandomizedSearchCV(
    RandomForestClassifier(random_state=42),
    param_distributions=param_distributions,
    n_iter=25, scoring="accuracy", cv=cv, random_state=42, n_jobs=-1
)
search.fit(X_train, y_train)
print("Best parameters:", search.best_params_)
print(f"Best mean CV accuracy: {search.best_score_:.4f}")
print(f"Held-out test accuracy: {accuracy_score(y_test, search.predict(X_test)):.4f}")
