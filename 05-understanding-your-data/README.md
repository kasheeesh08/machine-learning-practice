
# Day 19 - Understanding Your Data

This folder contains practical implementations from Day 19 of the CampusX 100 Days of Machine Learning course.

## Topics Covered

- Understanding dataset dimensions.
- Inspecting random samples from a dataset.
- Exploring column data types and dataset information.
- Identifying missing values.
- Generating descriptive statistics.
- Detecting duplicate records.
- Performing correlation analysis with a target variable.

## Folder Structure

```text
05-understanding-your-data/
│
├── data/
│   └── train.csv
│
├── exercises/
│   ├── 01_dataset_shape.py
│   ├── 02_random_sample.py
│   ├── 03_dataset_info.py
│   ├── 04_missing_values.py
│   ├── 05_descriptive_statistics.py
│   ├── 06_duplicate_values.py
│   └── 07_correlation_analysis.py
│
├── reference/
│   ├── day19.ipynb
│   └── readme.md
│
└── README.md
```

## Exercises

| File | Description |
|---|---|
| `01_dataset_shape.py` | Check rows and columns using `df.shape` |
| `02_random_sample.py` | Inspect random records using `df.sample()` |
| `03_dataset_info.py` | Explore data types using `df.info()` |
| `04_missing_values.py` | Identify missing values |
| `05_descriptive_statistics.py` | Generate statistics using `df.describe()` |
| `06_duplicate_values.py` | Detect duplicate records |
| `07_correlation_analysis.py` | Analyse correlation with `Survived` |

## Dataset

The practicals use the Titanic training dataset (`train.csv`).

The target variable for correlation analysis is `Survived`.

## Technologies Used

- Python
- Pandas

## Installation

```bash
pip install pandas
```

## Running an Exercise

Run individual exercises from the repository root:

```bash
python 05-understanding-your-data/exercises/01_dataset_shape.py
```

Replace the filename to run another exercise.

---

Part of my hands-on implementation of the CampusX 100 Days of Machine Learning course.
