# OPTICS Clustering

## Overview
OPTICS (Ordering Points To Identify the Clustering Structure) is a density-based clustering algorithm. It creates an ordering of points and reachability distances, helping reveal clusters with varying density.

This is additional practice beyond the original CampusX source ZIP. The exercises use generated datasets; no external dataset is required.

## Key concepts
- Core distance and reachability distance
- OPTICS ordering and reachability plot
- `min_samples` and `max_eps`
- Cluster extraction using `xi`
- Noise points (label `-1`)
- Comparison with DBSCAN

## Exercises
1. `01_optics_visualization.py` — fit OPTICS and visualize the resulting clusters.
2. `02_reachability_plot.py` — plot reachability distances in OPTICS ordering.
3. `03_optics_parameter_experiment.py` — explore the effect of `min_samples`.
4. `04_compare_dbscan_and_optics.py` — compare DBSCAN and OPTICS on two-moons data.

## Install dependencies
```powershell
python -m pip install numpy matplotlib scikit-learn
```

## Run from repository root
```powershell
python .\optics-clustering\exercises\01_optics_visualization.py
python .\optics-clustering\exercises\02_reachability_plot.py
python .\optics-clustering\exercises\03_optics_parameter_experiment.py
python .\optics-clustering\exercises\04_compare_dbscan_and_optics.py
```

## Notes
- OPTICS is density-based and does not require specifying the number of clusters in advance.
- `min_samples` influences the local density requirement.
- `max_eps` limits the neighborhood radius considered by the algorithm.
- With `cluster_method="xi"`, `xi` controls the steepness threshold used to extract clusters.
- Noise points receive label `-1`.
- Scale features when their units or ranges differ substantially.
