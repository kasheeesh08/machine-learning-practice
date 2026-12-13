# Day 40: Iterative Imputer

## Overview

This folder contains practical exercises on **Iterative Imputation**, following the Day 40 reference notebook.

The exercises use the `50_Startups.csv` dataset to understand how missing numerical values can be estimated using Linear Regression.

## Concepts Covered

- Missing value imputation
- Initial mean imputation
- Linear Regression
- Predicting missing values using other features
- Sequential feature-wise imputation
- Repeated iterations of imputation
- Comparing imputed values between iterations

## Folder Structure

```text
25-iterative-imputer/
├── exercises/
│   ├── 01_load_and_prepare_dataset.py
│   ├── 02_mean_imputation_initial_iteration.py
│   ├── 03_first_iteration_linear_regression.py
│   ├── 04_second_iteration_linear_regression.py
│   └── 05_third_iteration_linear_regression.py
├── reference/
│   ├── step-by-step.ipynb
│   └── readme.md
├── 50_Startups.csv
└── README.md
```

## Exercises

| No. | Exercise | Description |
|---|---|---|
| 01 | Load and Prepare Dataset | Load the dataset, select numerical columns, and introduce missing values. |
| 02 | Initial Mean Imputation | Replace missing values with column means to create the initial dataset. |
| 03 | First Iteration | Estimate missing values using Linear Regression. |
| 04 | Second Iteration | Repeat the estimation using values from the first iteration. |
| 05 | Third Iteration | Perform another round of estimation and compare the results. |

## Dataset

**50_Startups.csv**

The dataset contains startup information, including R&D Spend, Administration, Marketing Spend, and Profit.

## Running an Exercise

Run commands from the repository root:

```powershell
python .\25-iterative-imputer\exercises\01_load_and_prepare_dataset.py
```

Replace the filename with the exercise you want to execute.

## Reference Material

The original notebook and accompanying readme are available in the `reference/` folder.

---

*Part of my Machine Learning practice journey following the CampusX 100 Days of Machine Learning playlist.*