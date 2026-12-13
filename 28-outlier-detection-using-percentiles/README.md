# Day 44: Outlier Detection Using Percentiles

## Overview

This folder contains practical exercises on detecting and handling outliers using the **Percentile Method**, following the Day 44 CampusX reference notebook.

The exercises use the `weight-height.csv` dataset.

## Concepts Covered

- Exploring numerical distributions
- Descriptive statistics
- Percentiles and quantiles
- 1st and 99th percentile boundaries
- Outlier detection
- Outlier trimming
- Outlier capping
- Winsorization
- Comparing distributions before and after outlier treatment
- Histograms and boxplots

## Folder Structure

```text
28-outlier-detection-using-percentiles/
├── exercises/
│   ├── 01_load_and_explore_dataset.py
│   ├── 02_calculate_percentile_boundaries.py
│   ├── 03_outlier_trimming_percentiles.py
│   └── 04_outlier_capping_percentiles.py
├── reference/
│   ├── day44.ipynb
│   └── readme.md
├── weight-height.csv
└── README.md
```

## Exercises

| No. | Exercise | Description |
|---|---|---|
| 01 | Load and Explore Dataset | Inspect the dataset using descriptive statistics, histograms, and boxplots. |
| 02 | Calculate Percentile Boundaries | Calculate the 1st and 99th percentiles. |
| 03 | Outlier Trimming | Remove records outside the percentile boundaries. |
| 04 | Outlier Capping | Replace outlier values with their respective percentile boundaries using Winsorization. |

## Important Concepts

**Upper Limit:** 99th percentile

**Lower Limit:** 1st percentile

**Trimming:** Removes records outside the specified boundaries.

**Capping (Winsorization):** Replaces values outside the boundaries with the corresponding boundary values while preserving the number of rows.

## Dataset

**weight-height.csv**

The dataset contains gender, height, and weight information.

## Running an Exercise

Run commands from the repository root:

```powershell
python .\28-outlier-detection-using-percentiles\exercises\01_load_and_explore_dataset.py
```

Replace the filename to execute another exercise.

## Reference Material

The original notebook and accompanying readme are available in the `reference/` folder.

---

*Part of my Machine Learning practice journey following the CampusX 100 Days of Machine Learning playlist.*