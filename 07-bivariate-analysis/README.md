
# Day 21 - Bivariate Analysis

This folder contains practical implementations from Day 21 of the CampusX 100 Days of Machine Learning course.

## Topics Covered

Bivariate analysis studies the relationship between two variables.

### 1. Numerical vs Numerical
- Scatterplot
- Lineplot

### 2. Numerical vs Categorical
- Bar plot
- Box plot
- Distribution plot

### 3. Categorical vs Categorical
- Heatmap
- Clustermap

### 4. Multiple Variable Analysis
- Pairplot

## Folder Structure

```text
07-bivariate-analysis/
│
├── data/
│   └── train.csv
│
├── exercises/
│   ├── 01_scatterplot.py
│   ├── 02_barplot.py
│   ├── 03_boxplot.py
│   ├── 04_distribution_plot.py
│   ├── 05_heatmap.py
│   ├── 06_clustermap.py
│   ├── 07_pairplot.py
│   └── 08_lineplot.py
│
└── README.md
```

## Exercises

| File | Description |
|---|---|
| `01_scatterplot.py` | Analyse total bill vs tip |
| `02_barplot.py` | Compare average age by passenger class and sex |
| `03_boxplot.py` | Compare age distributions by sex and survival |
| `04_distribution_plot.py` | Compare age distributions by survival status |
| `05_heatmap.py` | Analyse passenger class and survival |
| `06_clustermap.py` | Cluster passenger counts by Parch and survival |
| `07_pairplot.py` | Visualise relationships between Iris features |
| `08_lineplot.py` | Analyse passenger trends over time |

## Datasets Used

- **Tips:** Restaurant bills and tips.
- **Titanic:** Passenger information and survival records.
- **Iris:** Flower measurements and species.
- **Flights:** Monthly passenger records over time.

The Tips, Iris and Flights datasets are loaded using Seaborn's built-in dataset loader. The Titanic dataset is stored locally in the `data` directory.

## Technologies Used

- Python
- Pandas
- Seaborn
- Matplotlib

## Installation

```bash
pip install pandas seaborn matplotlib
```

## Running an Exercise

Run individual exercises from the repository root:

```bash
python 07-bivariate-analysis/exercises/01_scatterplot.py
```

Replace the filename to execute another exercise.

## Notes

- Some Seaborn datasets may require an internet connection for their initial download.
- Modern Seaborn syntax is used where older plotting functions have been deprecated.
- The heatmap and clustermap exercises use Pandas cross-tabulation.

---

Part of my hands-on implementation of the CampusX 100 Days of Machine Learning course.
