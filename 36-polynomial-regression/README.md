# Day 53: Polynomial Regression

## Overview

This folder contains practical exercises on Polynomial Regression, following the Day 53 CampusX reference notebook.

The exercises demonstrate how polynomial feature transformation allows Linear Regression models to learn nonlinear relationships.

## Concepts Covered

- Linear Regression baseline
- Polynomial Regression
- PolynomialFeatures
- Polynomial degree
- Feature transformation
- Train-test split
- R² Score
- Underfitting and overfitting
- Scikit-learn Pipeline
- StandardScaler
- Stochastic Gradient Descent
- 3D Polynomial Regression
- Multivariable polynomial features

## Folder Structure

```text
36-polynomial-regression/
├── exercises/
│   ├── 01_linear_regression_baseline.py
│   ├── 02_polynomial_features_regression.py
│   ├── 03_compare_polynomial_degrees.py
│   ├── 04_polynomial_regression_sgd.py
│   └── 05_3d_polynomial_regression.py
├── reference/
│   ├── polynomial-regression.ipynb
│   └── readme.md
└── README.md
```

## Exercises

| No. | Exercise | Description |
|---|---|---|
| 01 | Linear Regression Baseline | Fit a straight line to nonlinear data. |
| 02 | Polynomial Features Regression | Transform features and train a degree-2 model. |
| 03 | Compare Polynomial Degrees | Compare different degrees and understand underfitting and overfitting. |
| 04 | Polynomial Regression using SGD | Train a polynomial model using Stochastic Gradient Descent. |
| 05 | 3D Polynomial Regression | Fit and visualize a polynomial surface using two input features. |

## Important Formula

For a single feature and degree 2:

y = b0 + b1x + b2x²

For two features and degree 2:

z = b0 + b1x + b2y + b3x² + b4xy + b5y²

## Important Terms

- **PolynomialFeatures:** Generates additional polynomial and interaction features.
- **Degree:** Determines the highest power of the input features.
- **Underfitting:** Model is too simple to capture the relationship.
- **Overfitting:** Model captures noise and may not generalize well.
- **Pipeline:** Combines preprocessing and model training steps.
- **SGDRegressor:** Learns model coefficients through iterative gradient updates.

## Dataset

No external CSV is required. The exercises generate synthetic datasets using NumPy.

## Running an Exercise

Run commands from the repository root:

```powershell
python .\36-polynomial-regression\exercises\01_linear_regression_baseline.py
```

Replace the filename to run another exercise.

## Reference Material

The original CampusX notebook and accompanying readme are stored in the `reference/` folder.

## Implementation Notes

Some notebook issues have been corrected in the Python exercises:

- Each polynomial degree uses its own fitted transformer.
- The 3D visualization uses correctly shaped prediction grids.
- The 3D polynomial model uses degree 2 to match the generated target relationship.

---

*Part of my Machine Learning practice journey following the CampusX 100 Days of Machine Learning playlist.*