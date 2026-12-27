# Feature Selection

## Overview
Feature selection chooses a subset of existing input features. It differs from dimensionality reduction methods such as PCA, which create transformed components.

## Methods covered
- **Filter methods:** evaluate features using dataset statistics, such as variance, correlation, or univariate statistical tests.
- **Wrapper methods:** repeatedly train/evaluate an estimator on feature subsets; this topic uses Recursive Feature Elimination (RFE).
- **Embedded methods:** perform selection as part of model fitting; this topic uses L1-regularized logistic regression and tree-based feature importance.

## Exercises
1. `01_filter_methods.py` — variance threshold, ANOVA SelectKBest, and highly correlated feature pairs.
2. `02_wrapper_methods_rfe.py` — Recursive Feature Elimination and a held-out test evaluation.
3. `03_embedded_methods_l1_and_tree.py` — L1 and random-forest-based selection.
4. `04_compare_feature_selection_methods.py` — compare the three families on the same train/test split.

## Setup
```powershell
python -m pip install numpy pandas scikit-learn
```

## Run
Run each exercise from the repository root:
```powershell
python .\feature-selection\exercises\01_filter_methods.py
python .\feature-selection\exercises\02_wrapper_methods_rfe.py
python .\feature-selection\exercises\03_embedded_methods_l1_and_tree.py
python .\feature-selection\exercises\04_compare_feature_selection_methods.py
```

## Notes
- All exercises use scikit-learn's built-in Breast Cancer Wisconsin dataset; no external CSV is needed.
- Feature selection must be fitted using training data only. The exercises split the data before fitting selectors where model evaluation is performed, helping avoid test-set leakage.
- Scores can vary with estimator settings and dataset split. Compare methods on the same split and interpret performance alongside the number and meaning of selected features.
- Correlation is not proof of causation, and univariate tests may miss features that are useful only through interactions.
