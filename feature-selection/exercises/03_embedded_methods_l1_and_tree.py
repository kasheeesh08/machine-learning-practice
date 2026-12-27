"""Embedded feature selection using L1-regularized logistic regression and a tree model."""
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

X, y = load_breast_cancer(return_X_y=True, as_frame=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# L1 penalty can shrink some coefficients exactly to zero.
l1_pipeline = make_pipeline(
    StandardScaler(),
    LogisticRegression(penalty="l1", solver="liblinear", C=0.1, max_iter=5000, random_state=42)
)
l1_pipeline.fit(X_train, y_train)
l1_model = l1_pipeline.named_steps["logisticregression"]
l1_mask = np.abs(l1_model.coef_[0]) > 1e-8
l1_features = X.columns[l1_mask]
print("L1-selected features:", list(l1_features))

# Random forest importance is used by SelectFromModel to retain stronger features.
forest = RandomForestClassifier(n_estimators=300, random_state=42)
forest.fit(X_train, y_train)
selector = SelectFromModel(forest, threshold="median", prefit=True)
tree_features = X.columns[selector.get_support()]
print("\nTree-selected features:", list(tree_features))

for label, features in [("L1", l1_features), ("Random forest", tree_features)]:
    if len(features) == 0:
        print(f"{label}: no features selected at this setting")
        continue
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, random_state=42))
    model.fit(X_train[features], y_train)
    pred = model.predict(X_test[features])
    print(f"{label} selection — {len(features)} features, test accuracy: {accuracy_score(y_test, pred):.4f}")
