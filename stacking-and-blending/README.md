# Day 68 — Stacking and Blending

## Topics Covered
- Ensemble Learning
- Stacking Classifier
- Base Estimators
- Meta-model / Final Estimator
- Out-of-fold predictions
- Cross-validation in Stacking
- Model comparison

## Exercises

1. `01_compare_base_models.py` — Compare Random Forest, KNN and Gradient Boosting.
2. `02_stacking_classifier.py` — Implement a Stacking Classifier using Logistic Regression as the final estimator.
3. `03_stacking_configuration_experiment.py` — Experiment with different final estimators and cross-validation settings.

## Dataset

`reference/heart.csv`

The dataset contains heart disease-related features and a binary target column.

## Key Concepts

- **Base estimators:** Individual models used in the ensemble.
- **Meta-model:** The model that learns how to combine predictions from the base estimators.
- **Stacking:** An ensemble method that trains a final estimator using predictions from multiple base models.
- **Cross-validation:** Used to generate out-of-fold predictions for training the final estimator.
- **Blending:** A related ensemble technique, but not implemented in the original Day 68 notebook.

## Reference

Original CampusX notebook: `reference/Untitled.ipynb`