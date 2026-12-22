# Spectral Clustering

## Overview
Spectral Clustering is a graph-based clustering algorithm. It uses relationships between data points, graph Laplacians and eigenvectors to transform data before clustering.

## Concepts Covered
- Similarity and affinity matrices
- RBF kernel
- Nearest-neighbour graphs
- Degree matrix
- Graph Laplacian
- Eigenvalues and eigenvectors
- Spectral embedding
- K-Means as the final clustering step

## Exercises
1. `01_spectral_clustering_visualization.py` — Basic Spectral Clustering.
2. `02_affinity_matrix_visualization.py` — Understand pairwise similarities.
3. `03_neighbour_parameter_experiment.py` — Experiment with graph neighbourhood size.
4. `04_compare_clustering_algorithms.py` — Compare K-Means, Spectral Clustering and DBSCAN.

## Installation
```bash
python -m pip install numpy pandas matplotlib scikit-learn
```

## Run
Run scripts from the repository root:
```bash
python spectral-clustering/exercises/01_spectral_clustering_visualization.py
```

## Dataset
All exercises use generated datasets. No external dataset is required.

## Key Takeaway
Spectral Clustering uses graph relationships and eigenvectors to identify clusters that may not be easily separated using ordinary distance-based clustering.
