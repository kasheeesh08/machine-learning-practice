"""Build a stacking classifier with out-of-fold predictions."""
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier, StackingClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

base_estimators = [
    ("rf", RandomForestClassifier(n_estimators=150, random_state=42)),
    ("gb", GradientBoostingClassifier(random_state=42)),
    ("svc", make_pipeline(StandardScaler(), SVC(probability=True, random_state=42))),
]
stack = StackingClassifier(
    estimators=base_estimators,
    final_estimator=LogisticRegression(max_iter=3000),
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
    n_jobs=-1
)
stack.fit(X_train, y_train)
predictions = stack.predict(X_test)
print("Stacking accuracy:", round(accuracy_score(y_test, predictions), 4))
print(classification_report(y_test, predictions, target_names=load_breast_cancer().target_names))
