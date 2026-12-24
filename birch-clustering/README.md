# BIRCH Clustering

## Overview
BIRCH (Balanced Iterative Reducing and Clustering using Hierarchies) is a hierarchical clustering algorithm designed to handle large datasets efficiently. It builds a compact CF tree containing summaries of groups of observations.

## Concepts Covered
- Clustering Features (CF)
- CF = (N, LS, SS)
- CF Tree
- Threshold and branching factor
- Subcluster centres
- Incremental learning using `partial_fit()`
- Final global clustering
- Comparison with K-Means

## Exercises
1. `01_birch_visualization.py` — Basic BIRCH clustering.
2. `02_threshold_experiment.py` — Experiment with threshold.
3. `03_incremental_birch.py` — Learn incrementally using batches.
4. `04_compare_kmeans_and_birch.py` — Compare BIRCH with K-Means.

## Installation
```bash
python -m pip install numpy pandas matplotlib scikit-learn
```

## Run
Run scripts from the repository root:
```bash
python birch-clustering/exercises/01_birch_visualization.py
```

## Dataset
All exercises use generated datasets. No external dataset is required.

## Key Takeaway
BIRCH summarises observations into Clustering Features and stores them in a CF tree. This compact representation makes it useful for incremental clustering and large datasets.
