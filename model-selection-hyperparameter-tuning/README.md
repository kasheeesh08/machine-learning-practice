# Model Selection and Hyperparameter Tuning

## Overview
Practice validation, cross-validation, hyperparameter search and fair model evaluation.

## Exercises
1. `01_cross_validation_basics.py` — holdout validation and stratified 5-fold cross-validation.
2. `02_grid_search_cv.py` — exhaustive search over a small Logistic Regression parameter grid.
3. `03_randomized_search_cv.py` — randomized search over Random Forest hyperparameters.
4. `04_compare_search_strategies.py` — compare default, grid-search and randomized-search models.

## Install
```bash
python -m pip install numpy scipy scikit-learn
```

## Dataset
All exercises use scikit-learn's built-in Breast Cancer Wisconsin dataset; no external files are needed.

## Important practice
- Split off the test set before tuning.
- Perform scaling inside a Pipeline so it is refitted within each CV fold.
- Use stratified folds for classification.
- Choose scoring based on the problem, not accuracy by default.
- Do not repeatedly tune against the held-out test set.
