from sklearn.datasets import load_wine
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_wine(return_X_y=True)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for solver in ["svd", "lsqr", "eigen"]:
    model = make_pipeline(
        StandardScaler(),
        LinearDiscriminantAnalysis(solver=solver)
    )
    scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy")
    print(f"Solver: {solver:5s} | Fold scores: {scores.round(3)} | Mean: {scores.mean():.4f}")
