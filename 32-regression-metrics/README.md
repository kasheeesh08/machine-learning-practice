# Day 49: Regression Metrics

## Overview

This folder contains practical exercises on evaluating regression models using different performance metrics, following the Day 49 CampusX reference notebook.

The exercises use the placement dataset and a Linear Regression model to explore prediction errors, model fit, and the effect of adding additional features.

## Concepts Covered

- Linear Regression
- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score
- Adjusted R² Score
- Random feature experimentation
- Effect of adding additional features
- Feature relevance
- Target leakage

## Folder Structure

```text
32-regression-metrics/
├── exercises/
│   ├── 01_train_linear_regression_model.py
│   ├── 02_calculate_regression_metrics.py
│   ├── 03_calculate_adjusted_r2.py
│   ├── 04_effect_of_random_feature.py
│   └── 05_effect_of_useful_feature.py
├── reference/
│   ├── day49.ipynb
│   └── readme.md
├── placement.csv
└── README.md
```

## Exercises

| No. | Exercise | Description |
|---|---|---|
| 01 | Train Linear Regression Model | Load the dataset, train a regression model, and generate predictions. |
| 02 | Regression Evaluation Metrics | Calculate MAE, MSE, RMSE, and R². |
| 03 | Adjusted R² | Calculate adjusted R² using the number of observations and features. |
| 04 | Random Feature Experiment | Examine the effect of adding a random feature. |
| 05 | Useful Feature Experiment | Examine the effect of adding a highly correlated feature. |

## Important Formulas

**Mean Absolute Error**

MAE = Average of absolute prediction errors.

**Mean Squared Error**

MSE = Average of squared prediction errors.

**Root Mean Squared Error**

RMSE = Square root of MSE.

**Adjusted R²**

Adjusted R² = 1 - ((1 - R²) × (n - 1) / (n - k - 1))

Where:
- `n`: Number of observations.
- `k`: Number of input features.

## Dataset

**placement.csv**

Contains CGPA and package information used for regression experiments.

## Running an Exercise

Run commands from the repository root:

```powershell
python .\32-regression-metrics\exercises\01_train_linear_regression_model.py
```

Replace the filename to run another exercise.

## Reference Material

The original notebook and accompanying readme are available in the `reference/` folder.

## Important Note

The useful-feature experiment constructs an artificial feature using the target variable. It is intended for understanding metric behavior, not for building a valid predictive model.

---

*Part of my Machine Learning practice journey following the CampusX 100 Days of Machine Learning playlist.*