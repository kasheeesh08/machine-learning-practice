# Ensemble Learning

## Overview
Ensemble learning combines multiple models to obtain a prediction that can be more robust or accurate than an individual model. This practice set covers voting, bagging, boosting, and stacking.

## Exercises
1. `01_voting_classifier.py` — compare hard and soft voting.
2. `02_bagging_classifier.py` — compare a decision tree, bagging, and random forest.
3. `03_stacking_classifier.py` — combine base estimators using out-of-fold predictions and a final estimator.
4. `04_compare_ensemble_methods.py` — compare voting, bagging, AdaBoost, gradient boosting, and stacking.

## Setup
```bash
python -m pip install numpy scikit-learn
```

## Run
Run each script from the repository root:
```powershell
python .\ensemble-learning\exercises\01_voting_classifier.py
python .\ensemble-learning\exercises\02_bagging_classifier.py
python .\ensemble-learning\exercises\03_stacking_classifier.py
python .\ensemble-learning\exercises\04_compare_ensemble_methods.py
```

## Key concepts
- **Voting:** combines predictions from different estimators. Hard voting uses class labels; soft voting averages predicted probabilities.
- **Bagging:** trains models on bootstrap samples and aggregates their predictions; it primarily helps reduce variance.
- **Boosting:** trains learners sequentially so later learners focus on errors or residuals from earlier learners.
- **Stacking:** trains a meta-model using out-of-fold predictions from base estimators.

All exercises use scikit-learn's built-in Breast Cancer Wisconsin dataset. No external data file is required. Use the same held-out test split for fair comparison; do not tune on the test set.
