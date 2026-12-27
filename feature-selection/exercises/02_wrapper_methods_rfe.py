"""Wrapper feature selection with Recursive Feature Elimination (RFE)."""
from sklearn.datasets import load_breast_cancer
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

X, y = load_breast_cancer(return_X_y=True, as_frame=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scale inside the estimator pipeline used by RFE.
estimator = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, random_state=42))
rfe = RFE(estimator=estimator, n_features_to_select=10, step=1)
rfe.fit(X_train, y_train)

selected = X.columns[rfe.support_]
print("Selected features:")
for feature, rank in zip(X.columns, rfe.ranking_):
    if rank == 1:
        print("-", feature)

model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, random_state=42))
model.fit(X_train[selected], y_train)
predictions = model.predict(X_test[selected])
print(f"\nTest accuracy using selected features: {accuracy_score(y_test, predictions):.4f}")
print("Selected feature count:", len(selected))
