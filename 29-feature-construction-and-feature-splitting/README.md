# Day 45: Feature Construction and Feature Splitting

## Overview

This folder contains practical exercises on Feature Construction and Feature Splitting, following the Day 45 CampusX reference notebook.

The exercises use the Titanic `train.csv` dataset to explore how existing data can be transformed into meaningful features to improve machine learning models.

## Concepts Covered

- Logistic Regression
- Cross-validation
- Baseline model accuracy
- Feature Construction
- Family Size calculation
- Family Type categorization
- Feature Splitting
- Extracting passenger titles from names
- Survival rate analysis by title
- Creating binary features

## Folder Structure

```text
29-feature-construction-and-feature-splitting/
├── exercises/
│   ├── 01_baseline_logistic_regression.py
│   ├── 02_family_feature_construction.py
│   └── 03_extract_passenger_titles.py
├── reference/
│   ├── day45.ipynb
│   └── readme.md
├── train.csv
└── README.md
```

## Exercises

| No. | Exercise | Description |
|---|---|---|
| 01 | Baseline Logistic Regression | Establish baseline model accuracy using 20-fold cross-validation. |
| 02 | Family Feature Construction | Create Family Size and Family Type features and compare model accuracy. |
| 03 | Extract Passenger Titles | Extract titles from passenger names, analyze survival rates, and create an Is_Married feature. |

## Important Concepts

**Feature Construction:** Creating new features from existing variables to provide more useful information to a machine learning model.

**Feature Splitting:** Extracting meaningful information from an existing column, such as extracting passenger titles from names.

**Family Size:**

Family Size = SibSp + Parch + 1

**Family Type:**
- 0: Alone
- 1: Small family (2–4 members)
- 2: Large family (more than 4 members)

## Dataset

**train.csv**

The Titanic dataset contains passenger information, including age, passenger class, family relationships, names, and survival status.

## Running an Exercise

Run commands from the repository root:

```powershell
python .\29-feature-construction-and-feature-splitting\exercises\01_baseline_logistic_regression.py
```

Replace the filename to execute another exercise.

## Reference Material

The original notebook and accompanying readme are available in the `reference/` folder.

---

*Part of my Machine Learning practice journey following the CampusX 100 Days of Machine Learning playlist.*