# Gaussian Mixture Models (GMM)

## Overview
Gaussian Mixture Models are probabilistic clustering algorithms. They represent data as a mixture of Gaussian distributions and use the Expectation-Maximization (EM) algorithm to estimate the model parameters.

## Concepts Covered
- Gaussian distributions
- Mean, covariance and mixture weights
- Expectation-Maximization (E-step and M-step)
- Soft clustering and hard clustering
- `predict()` and `predict_proba()`
- Choosing components using AIC and BIC
- Comparing K-Means and GMM

## Exercises
1. `01_gmm_visualization.py` — Visualize GMM clustering.
2. `02_soft_vs_hard_clustering.py` — Compare cluster assignments and probabilities.
3. `03_choose_components_with_bic_aic.py` — Select the number of components.
4. `04_compare_kmeans_and_gmm.py` — Compare K-Means and GMM.

## Installation
```bash
python -m pip install numpy pandas matplotlib scikit-learn
```

## Run
Run scripts from the repository root:
```bash
python gaussian-mixture-models/exercises/01_gmm_visualization.py
```

## Dataset
All exercises use generated datasets. No external dataset is required.

## Key Takeaway
GMM performs probabilistic clustering by estimating the likelihood that each data point belongs to different Gaussian components.
