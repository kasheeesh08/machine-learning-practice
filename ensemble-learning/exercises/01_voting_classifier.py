"""Compare hard and soft voting classifiers on the breast cancer dataset."""
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

models = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    "SVC": make_pipeline(StandardScaler(), SVC(probability=True, random_state=42)),
}

for name, model in models.items():
    model.fit(X_train, y_train)
    print(f"{name}: {accuracy_score(y_test, model.predict(X_test)):.4f}")

for voting in ("hard", "soft"):
    ensemble = VotingClassifier(estimators=list(models.items()), voting=voting)
    ensemble.fit(X_train, y_train)
    predictions = ensemble.predict(X_test)
    print(f"\n{voting.title()} voting accuracy: {accuracy_score(y_test, predictions):.4f}")
    print(classification_report(y_test, predictions, target_names=load_breast_cancer().target_names))
