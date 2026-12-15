# Day 47: Principal Component Analysis (PCA)

## Overview

This folder contains practical exercises on **Principal Component Analysis (PCA)**, following the Day 47 CampusX reference notebook.

The exercises use a synthetically generated dataset containing two classes and three numerical features.

## Concepts Covered

- Synthetic dataset generation
- Multivariate normal distribution
- Three-dimensional data visualization
- Standard Scaling
- Covariance Matrix
- Eigenvalues and Eigenvectors
- Principal Component Selection
- Dimensionality Reduction
- Data Projection
- Explained Variance Ratio

## Folder Structure

```text
30-pca/
├── exercises/
│   ├── 01_generate_and_visualize_dataset.py
│   ├── 02_standard_scaling_and_covariance.py
│   ├── 03_calculate_eigenvalues_eigenvectors.py
│   └── 04_principal_component_projection.py
├── reference/
│   ├── pca_step_by_step.ipynb
│   └── readme.md
└── README.md
```

## Exercises

| No. | Exercise | Description |
|---|---|---|
| 01 | Generate and Visualize Dataset | Generate two classes of synthetic data and visualize them in 3D. |
| 02 | Standard Scaling and Covariance | Standardize the features and calculate the covariance matrix. |
| 03 | Eigenvalues and Eigenvectors | Calculate eigenvalues and eigenvectors from the covariance matrix. |
| 04 | Principal Component Projection | Select the two principal components, reduce dimensionality, and visualize the result. |

## Important Concepts

**Principal Component Analysis:** A dimensionality reduction technique that transforms features into new, uncorrelated variables called principal components.

**Covariance Matrix:** Describes how numerical features vary together.

**Eigenvectors:** Represent the directions of principal components.

**Eigenvalues:** Represent the variance captured along those directions.

**Dimensionality Reduction:** Reducing the number of features while retaining as much useful information as possible.

## Dataset

No external dataset is required. The exercises generate synthetic data using NumPy's multivariate normal distribution.

## Running an Exercise

Run commands from the repository root:

```powershell
python .\30-pca\exercises\01_generate_and_visualize_dataset.py
```

Replace the filename to execute another exercise.

## Reference Material

The original PCA notebook and accompanying readme are available in the `reference/` folder.

**Implementation note:** Exercise 4 selects eigenvectors corresponding to the two largest eigenvalues. This corrects the component-selection issue in the original notebook.

---

*Part of my Machine Learning practice journey following the CampusX 100 Days of Machine Learning playlist.*