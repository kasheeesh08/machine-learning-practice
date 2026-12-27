"""Compare filter, wrapper, and embedded feature selection methods."""
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.feature_selection import SelectKBest, f_classif, RFE, SelectFromModel
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

X, y = load_breast_cancer(return_X_y=True, as_frame=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

methods = {}
# Filter: univariate ANOVA F-test.
filter_selector = SelectKBest(score_func=f_classif, k=10).fit(X_train, y_train)
methods["Filter (SelectKBest)"] = X.columns[filter_selector.get_support()]

# Wrapper: RFE repeatedly removes less useful features.
rfe_estimator = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, random_state=42))
rfe = RFE(rfe_estimator, n_features_to_select=10).fit(X_train, y_train)
methods["Wrapper (RFE)"] = X.columns[rfe.support_]

# Embedded: tree-based feature importance.
forest = RandomForestClassifier(n_estimators=300, random_state=42).fit(X_train, y_train)
embedded = SelectFromModel(forest, threshold="median", prefit=True)
methods["Embedded (Random Forest)"] = X.columns[embedded.get_support()]

rows = []
for method, features in methods.items():
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, random_state=42))
    model.fit(X_train[features], y_train)
    pred = model.predict(X_test[features])
    rows.append({
        "Method": method,
        "Selected features": len(features),
        "Test accuracy": accuracy_score(y_test, pred),
        "Feature names": ", ".join(features)
    })

results = pd.DataFrame(rows)
print(results[["Method", "Selected features", "Test accuracy"]].to_string(index=False))
print("\nSelected feature names:")
for row in rows:
    print(f"\n{row['Method']}:\n{row['Feature names']}")
