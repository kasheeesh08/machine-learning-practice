"""Compare voting, bagging, boosting, and stacking on one held-out test set."""
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import (
    VotingClassifier, BaggingClassifier, RandomForestClassifier,
    AdaBoostClassifier, GradientBoostingClassifier, StackingClassifier
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
svc = make_pipeline(StandardScaler(), SVC(probability=True, random_state=42))
rf = RandomForestClassifier(n_estimators=150, random_state=42)

models = {
    "Voting (soft)": VotingClassifier([("lr", lr), ("svc", svc), ("rf", rf)], voting="soft"),
    "Bagging": BaggingClassifier(estimator=DecisionTreeClassifier(), n_estimators=50, random_state=42),
    "AdaBoost": AdaBoostClassifier(n_estimators=100, learning_rate=0.5, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    "Stacking": StackingClassifier(
        estimators=[("rf", rf), ("svc", svc)],
        final_estimator=LogisticRegression(max_iter=3000),
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    ),
}

print(f"{'Method':<20} {'Accuracy':>10} {'F1 (macro)':>12}")
print("-" * 44)
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    print(f"{name:<20} {accuracy_score(y_test, pred):>10.4f} {f1_score(y_test, pred, average='macro'):>12.4f}")
