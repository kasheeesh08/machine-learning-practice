# Day 43: Outlier Removal Using IQR Method

## Overview

This folder contains practical exercises on detecting and handling outliers using the **Interquartile Range (IQR) method**, following the Day 43 CampusX reference notebook.

The exercises use the `placement.csv` dataset.

## Concepts Covered

- Exploring numerical distributions
- Quartiles and percentiles
- Interquartile Range (IQR)
- Upper and lower outlier boundaries
- Outlier detection
- Outlier trimming
- Outlier capping
- Comparing distributions before and after outlier treatment
- Histograms and boxplots

## Folder Structure

```text
27-outlier-removal-using-iqr-method/
├── exercises/
│   ├── 01_load_and_explore_dataset.py
│   ├── 02_calculate_iqr_boundaries.py
│   ├── 03_find_outliers_using_iqr.py
│   ├── 04_outlier_trimming_iqr.py
│   └── 05_outlier_capping_iqr.py
├── reference/
│   ├── day42.ipynb
│   └── readme.md
├── placement.csv
└── README.md
```

## Exercises

| No. | Exercise | Description |
|---|---|---|
| 01 | Load and Explore Dataset | Inspect the dataset using distributions, descriptive statistics, and boxplots. |
| 02 | Calculate IQR Boundaries | Calculate quartiles, IQR, and upper and lower limits. |
| 03 | Find Outliers | Identify upper and lower outliers using IQR boundaries. |
| 04 | Outlier Trimming | Remove upper outliers and compare distributions before and after trimming. |
| 05 | Outlier Capping | Replace upper and lower outliers with their respective IQR boundaries. |

## Important Formulas

**Interquartile Range:**

IQR = Q3 - Q1

**Lower Limit:**

Lower Limit = Q1 - (1.5 × IQR)

**Upper Limit:**

Upper Limit = Q3 + (1.5 × IQR)

## Dataset

**placement.csv**

The dataset contains placement-related information, including CGPA and placement exam marks.

## Running an Exercise

Run commands from the repository root:

```powershell
python .\27-outlier-removal-using-iqr-method\exercises\01_load_and_explore_dataset.py
```

Replace the filename to execute another exercise.

## Reference Material

The original notebook and accompanying readme are available in the `reference/` folder.

---

*Part of my Machine Learning practice journey following the CampusX 100 Days of Machine Learning playlist.*