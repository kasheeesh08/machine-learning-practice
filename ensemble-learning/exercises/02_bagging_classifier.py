"""Compare a decision tree with bagging ensembles."""
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

models = {
    "Single decision tree": DecisionTreeClassifier(random_state=42),
    "Bagging (50 trees)": BaggingClassifier(
        estimator=DecisionTreeClassifier(random_state=42),
        n_estimators=50, max_samples=1.0, max_features=1.0,
        bootstrap=True, random_state=42, n_jobs=-1
    ),
    "Random forest": RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
}

for name, model in models.items():
    model.fit(X_train, y_train)
    print(f"{name}: accuracy={accuracy_score(y_test, model.predict(X_test)):.4f}")
