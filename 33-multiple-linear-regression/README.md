# Day 50: Multiple Linear Regression

## Overview

This folder contains practical exercises on Multiple Linear Regression, following the Day 50 CampusX reference notebooks.

The exercises cover two implementations:

- Multiple Linear Regression using Scikit-learn with synthetic data.
- Multiple Linear Regression on the Diabetes dataset, including a custom implementation from scratch.

## Concepts Covered

- Synthetic regression data generation
- Multiple input features
- Train-test splitting
- Multiple Linear Regression
- Model training and prediction
- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- R² Score
- Regression plane visualization
- Coefficients and intercept
- Diabetes dataset
- Normal Equation
- Matrix operations using NumPy
- Custom `MeraLR` class

## Folder Structure

```text
33-multiple-linear-regression/
├── exercises/
│   ├── 01_generate_data_and_train_model.py
│   ├── 02_evaluate_and_visualize_regression_plane.py
│   ├── 03_sklearn_diabetes_regression.py
│   └── 04_multiple_linear_regression_from_scratch.py
├── reference/
│   ├── multiple_linear_regression.ipynb
│   ├── code-from-scratch.ipynb
│   └── readme.md
└── README.md
```

## Exercises

| No. | Exercise | Description |
|---|---|---|
| 01 | Generate Data and Train Model | Generate synthetic data with two features and train a regression model. |
| 02 | Evaluate and Visualize Regression Plane | Calculate regression metrics, inspect model parameters, and visualize the regression plane. |
| 03 | Scikit-learn Diabetes Regression | Train and evaluate a multiple regression model on the Diabetes dataset. |
| 04 | Multiple Linear Regression From Scratch | Implement a custom regression class using the Normal Equation. |

## Important Formula

Multiple Linear Regression:

y = b0 + b1x1 + b2x2 + ... + bkxk

Where:
- `y`: Predicted output.
- `b0`: Intercept.
- `b1, b2, ..., bk`: Feature coefficients.
- `x1, x2, ..., xk`: Input features.

**Normal Equation:**

β = (XᵀX)⁻¹Xᵀy

This formula calculates the model coefficients directly using matrix operations.

## Datasets

No external CSV is required.

- Exercise 1 and 2 generate synthetic data using `make_regression()`.
- Exercise 3 and 4 load the Diabetes dataset using `load_diabetes()` from Scikit-learn.

## Running an Exercise

Run commands from the repository root:

```powershell
python .\33-multiple-linear-regression\exercises\01_generate_data_and_train_model.py
```

Replace the filename to execute another exercise.

## Dependencies

The exercises use:
- NumPy
- Pandas
- Scikit-learn
- Plotly
- Plotly Graph Objects

## Reference Material

The two original notebooks and accompanying readme are available in the `reference/` folder.

---

*Part of my Machine Learning practice journey following the CampusX 100 Days of Machine Learning playlist.*