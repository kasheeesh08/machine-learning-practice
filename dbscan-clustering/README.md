# DBSCAN Clustering

## Topics Covered
- Density-Based Clustering
- DBSCAN
- Epsilon (eps)
- Minimum Samples (min_samples)
- Core Points
- Border Points
- Noise Points
- Parameter Selection
- K-Means vs DBSCAN

## Exercises

1. `01_dbscan_visualization.py` — Apply DBSCAN to nonlinear data.
2. `02_core_border_noise_points.py` — Identify core, border and noise points.
3. `03_dbscan_parameter_experiment.py` — Experiment with eps and min_samples.
4. `04_kmeans_vs_dbscan.py` — Compare K-Means and DBSCAN.

## Dataset

Synthetic datasets generated using `sklearn.datasets.make_moons`.

No external dataset is required.

## Key Concepts

- **DBSCAN:** Density-based clustering algorithm.
- **eps:** Maximum distance defining a point's neighbourhood.
- **min_samples:** Minimum neighbourhood count required for a core point.
- **Core Point:** A point with sufficient neighbours within eps.
- **Border Point:** A non-core point within the neighbourhood of a core point.
- **Noise Point:** A point that does not belong to any cluster.

## Libraries
- NumPy
- Matplotlib
- Scikit-learn