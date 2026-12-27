"""Feature selection using filter methods: variance, correlation, and SelectKBest."""
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif
from sklearn.preprocessing import StandardScaler

X, y = load_breast_cancer(return_X_y=True, as_frame=True)
print("Original feature count:", X.shape[1])

# Remove features with very low variance (illustrative threshold).
variance_filter = VarianceThreshold(threshold=0.01)
X_variance = variance_filter.fit_transform(X)
print("After variance threshold:", X_variance.shape[1])

# Select the 10 features with the strongest univariate ANOVA relationship to y.
selector = SelectKBest(score_func=f_classif, k=10)
X_selected = selector.fit_transform(X, y)
selected_names = X.columns[selector.get_support()]
print("Top 10 ANOVA features:")
for name, score in sorted(zip(selected_names, selector.scores_[selector.get_support()]), key=lambda item: item[1], reverse=True):
    print(f"{name}: {score:.2f}")

# Correlation is useful for identifying redundant feature pairs.
corr = X.corr().abs()
upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
high_corr = [(col, row, upper.loc[row, col]) for col in upper.columns for row in upper.index if pd.notna(upper.loc[row, col]) and upper.loc[row, col] > 0.90]
print("\nHighly correlated pairs (absolute correlation > 0.90):", len(high_corr))
for first, second, value in high_corr[:10]:
    print(f"{first} <-> {second}: {value:.3f}")
