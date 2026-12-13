# Day 42: Outlier Removal Using Z-Score

## Overview

This folder contains practical exercises on detecting and handling outliers using the **3-Sigma Rule and Z-Score method**, following the Day 42 CampusX reference notebook.

The exercises use the `placement.csv` dataset.

## Concepts Covered

- Exploring numerical distributions
- Mean and standard deviation
- 3-Sigma Rule
- Upper and lower outlier boundaries
- Outlier detection
- Outlier trimming
- Z-score calculation
- Z-score-based outlier detection
- Outlier capping

## Folder Structure

```text
26-outlier-removal-using-zscore/
├── exercises/
│   ├── 01_load_and_explore_dataset.py
│   ├── 02_detect_outliers_using_three_sigma.py
│   ├── 03_outlier_trimming_three_sigma.py
│   ├── 04_zscore_outlier_detection.py
│   └── 05_outlier_capping_three_sigma.py
├── reference/
│   ├── day42.ipynb
│   └── readme.md
├── placement.csv
└── README.md
```

## Exercises

| No. | Exercise | Description |
|---|---|---|
| 01 | Load and Explore Dataset | Inspect the dataset, plot distributions, and examine skewness. |
| 02 | 3-Sigma Outlier Detection | Calculate statistical boundaries and identify outliers. |
| 03 | Outlier Trimming | Remove records outside the 3-Sigma boundaries. |
| 04 | Z-Score Detection | Calculate Z-scores and identify values outside ±3. |
| 05 | Outlier Capping | Replace outlier values with the upper or lower boundary. |

## Dataset

**placement.csv**

The dataset contains placement-related numerical information, including CGPA and placement exam marks.

## Running an Exercise

Run commands from the repository root:

```powershell
python .\26-outlier-removal-using-zscore\exercises\01_load_and_explore_dataset.py
```

Replace the filename to run another exercise.

## Reference Material

The original notebook and accompanying readme are available in the `reference/` folder.

---

*Part of my Machine Learning practice journey following the CampusX 100 Days of Machine Learning playlist.*