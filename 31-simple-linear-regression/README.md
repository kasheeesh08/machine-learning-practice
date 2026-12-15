# Day 48: Simple Linear Regression

## Overview

This folder contains practical exercises on **Simple Linear Regression**, following the Day 48 CampusX reference notebooks.

The exercises use the placement dataset to understand the relationship between CGPA and salary package.

Two implementations are covered:
- Linear Regression using Scikit-learn.
- Linear Regression implemented from scratch using Python and NumPy.

## Concepts Covered

- Simple Linear Regression
- Input features and target variables
- Train-test splitting
- Model training using `fit()`
- Predictions using `predict()`
- Regression line visualization
- Slope and intercept
- Regression equation
- Mathematical implementation of Linear Regression
- Building a custom machine learning class

## Folder Structure

```text
31-simple-linear-regression/
├── exercises/
│   ├── 01_load_and_explore_dataset.py
│   ├── 02_train_linear_regression_model.py
│   ├── 03_regression_line_and_coefficients.py
│   └── 04_linear_regression_from_scratch.py
├── reference/
│   ├── day48_sklearn_linear_regression.ipynb
│   ├── day48_linear_regression_from_scratch.ipynb
│   └── readme.md
├── placement.csv
└── README.md
```

## Exercises

| No. | Exercise | Description |
|---|---|---|
| 01 | Load and Explore Dataset | Load the placement dataset and visualize CGPA against package. |
| 02 | Train Linear Regression Model | Split the dataset, train a Scikit-learn model, and make a prediction. |
| 03 | Regression Line and Coefficients | Visualize the regression line and calculate slope and intercept. |
| 04 | Linear Regression From Scratch | Implement a custom Linear Regression class using NumPy. |

## Important Formula

Simple Linear Regression:

y = mx + b

Where:
- `y`: Predicted output.
- `x`: Input feature.
- `m`: Slope or coefficient.
- `b`: Intercept.

## Dataset

**placement.csv**

The dataset contains 200 observations with two columns:
- `cgpa`: Student CGPA.
- `package`: Placement package in LPA.

## Running an Exercise

Run commands from the repository root:

```powershell
python .\31-simple-linear-regression\exercises\01_load_and_explore_dataset.py
```

Replace the filename to execute another exercise.

## Reference Material

Both original notebooks and the accompanying readme are available in the `reference/` folder.

---

*Part of my Machine Learning practice journey following the CampusX 100 Days of Machine Learning playlist.*