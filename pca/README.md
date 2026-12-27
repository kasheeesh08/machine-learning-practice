# Principal Component Analysis (PCA)

## Overview
Principal Component Analysis is a linear dimensionality-reduction technique. It transforms correlated features into a smaller set of orthogonal principal components that capture as much variance as possible.

## Exercises
1. `01_pca_visualization.py` — standardize the Breast Cancer dataset and visualize a two-component PCA projection.
2. `02_explained_variance.py` — inspect individual and cumulative explained variance and find the number of components needed for 95% variance.
3. `03_choose_number_of_components.py` — compare component counts for several variance-retention thresholds and visualize the Digits dataset in 2D.
4. `04_pca_before_after_classification.py` — compare logistic-regression accuracy without PCA, with 95%-variance PCA, and with two components.

## Key concepts
- Feature standardization before PCA when features have different scales.
- Principal components are orthogonal directions of maximum remaining variance.
- `explained_variance_ratio_` reports the fraction of total variance captured by each component.
- Cumulative explained variance helps choose the number of components.
- PCA is unsupervised: it does not use class labels when learning the projection.
- Dimensionality reduction can improve efficiency, but it can also discard information useful for prediction.

## Install dependencies
```powershell
python -m pip install numpy matplotlib scikit-learn
```

## Run from the repository root
```powershell
python .\pca\exercises\01_pca_visualization.py
python .\pca\exercises\02_explained_variance.py
python .\pca\exercises\03_choose_number_of_components.py
python .\pca\exercises\04_pca_before_after_classification.py
```

The exercises use datasets bundled with scikit-learn; no external data files are required.
