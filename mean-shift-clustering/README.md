# Mean Shift Clustering

## Overview
Mean Shift is a non-parametric clustering algorithm that identifies dense regions in a dataset. It estimates cluster centres by repeatedly shifting points towards the mean of their local neighbourhood.

## Concepts Covered
- Kernel and bandwidth
- Density estimation
- Mean Shift convergence
- Cluster centres (modes)
- Bandwidth selection
- Automatic bandwidth estimation
- Comparison with K-Means and GMM

## Exercises
1. `01_mean_shift_visualization.py` — Basic Mean Shift clustering.
2. `02_bandwidth_experiment.py` — Study the effect of bandwidth.
3. `03_estimate_bandwidth.py` — Estimate bandwidth automatically.
4. `04_compare_clustering_algorithms.py` — Compare K-Means, GMM and Mean Shift.

## Installation
```bash
python -m pip install numpy pandas matplotlib scikit-learn
```

## Run
Run scripts from the repository root:
```bash
python mean-shift-clustering/exercises/01_mean_shift_visualization.py
```

## Dataset
All exercises use generated datasets. No external dataset is required.

## Key Takeaway
Mean Shift discovers clusters by locating density peaks. Its bandwidth parameter controls the neighbourhood size and strongly affects the resulting clusters.
