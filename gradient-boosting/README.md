# Day 67 — Gradient Boosting

## Topics Covered
- Introduction to Gradient Boosting
- Initial prediction using the target mean
- Residual calculation
- Decision Tree Regressor as a weak learner
- Sequential model training
- Learning rate
- Gradient Boosting from scratch
- Scikit-learn GradientBoostingRegressor

## Exercises

1. `01_initial_prediction_and_residuals.py` — Calculate initial predictions and residuals.
2. `02_decision_tree_on_residuals.py` — Train a decision tree on residuals.
3. `03_gradient_boosting_from_scratch.py` — Implement sequential boosting manually.
4. `04_sklearn_gradient_boosting.py` — Train and evaluate a Scikit-learn model.

## Key Concepts

- **Residual:** Difference between actual and predicted values.
- **Weak learner:** A relatively simple model that contributes to the ensemble.
- **Learning rate:** Controls how much each new learner changes the ensemble prediction.
- **Sequential learning:** Each new learner attempts to correct the errors of the current ensemble.
- **n_estimators:** Number of boosting stages.

## Dataset

Synthetic regression data generated using NumPy. No external dataset is required.

## Reference

Original CampusX notebook: `reference/gradient_boost_step_by_step.ipynb`