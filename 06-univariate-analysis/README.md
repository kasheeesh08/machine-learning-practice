
# Day 20 - Univariate Analysis

This folder contains practical implementations from Day 20 of the CampusX 100 Days of Machine Learning course.

## Topics Covered

### Categorical Data Analysis
- Countplot
- Pie chart
- Frequency distribution

### Numerical Data Analysis
- Histogram
- Distribution plot
- Boxplot
- Minimum value
- Maximum value
- Mean
- Skewness

## Folder Structure

```text
06-univariate-analysis/
│
├── data/
│   └── train.csv
│
├── exercises/
│   ├── 01_countplot.py
│   ├── 02_pie_chart.py
│   ├── 03_histogram.py
│   ├── 04_distribution_plot.py
│   ├── 05_boxplot.py
│   ├── 06_minimum_age.py
│   ├── 07_maximum_age.py
│   ├── 08_mean_age.py
│   └── 09_age_skewness.py
│
├── reference/
│   └── day20.ipynb
│
└── README.md
```

## Exercises

| File | Description |
|---|---|
| `01_countplot.py` | Visualise categorical frequencies |
| `02_pie_chart.py` | Visualise categorical proportions |
| `03_histogram.py` | Plot the age frequency distribution |
| `04_distribution_plot.py` | Visualise distribution with KDE |
| `05_boxplot.py` | Analyse spread and outliers |
| `06_minimum_age.py` | Calculate minimum age |
| `07_maximum_age.py` | Calculate maximum age |
| `08_mean_age.py` | Calculate average age |
| `09_age_skewness.py` | Measure distribution asymmetry |

## Dataset

The exercises use the Titanic training dataset (`train.csv`).

The primary numerical feature analysed is `Age`, while categorical analysis uses `Embarked` and `Sex`.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn

## Installation

```bash
pip install pandas numpy matplotlib seaborn
```

## Running an Exercise

Run individual exercises from the repository root:

```bash
python 06-univariate-analysis/exercises/01_countplot.py
```

Replace the filename to execute another exercise.

## Notes

- The deprecated Seaborn `distplot()` has been replaced with `histplot(kde=True)`.
- Missing age values are automatically ignored by Pandas statistical aggregation methods.
- Visualisations are displayed using Matplotlib.

---

Part of my hands-on implementation of the CampusX 100 Days of Machine Learning course.
