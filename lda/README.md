# Linear Discriminant Analysis (LDA)

## Overview
LDA is a supervised method used for classification and dimensionality reduction. It uses class labels to find projections that separate classes.

## Exercises
1. Visualize the Wine dataset in two LDA dimensions.
2. Train and evaluate an LDA classifier.
3. Compare PCA and LDA projections.
4. Compare LDA solvers using cross-validation.

## Dependencies
```bash
python -m pip install numpy matplotlib scikit-learn
```

## Notes
- PCA is unsupervised; LDA uses target labels.
- For C classes, LDA can produce at most C - 1 discriminant components.
- Fit preprocessing and LDA only on training data when evaluating predictive performance; use a Pipeline to avoid leakage.
