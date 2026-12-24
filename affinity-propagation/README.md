# Affinity Propagation

## Overview
Affinity Propagation is a clustering algorithm that identifies representative observations called exemplars. It uses iterative message passing between data points to determine cluster representatives and assign observations to clusters.

## Concepts Covered
- Pairwise similarity
- Exemplar selection
- Responsibility messages
- Availability messages
- Preference
- Damping
- Convergence
- Comparison with K-Means

## Exercises
1. `01_affinity_propagation_visualization.py` — Basic clustering and exemplar visualization.
2. `02_similarity_matrix.py` — Explore pairwise similarities.
3. `03_preference_experiment.py` — Study the effect of preference.
4. `04_compare_kmeans_and_affinity_propagation.py` — Compare the two algorithms.

## Installation
```bash
python -m pip install numpy pandas matplotlib scikit-learn
```

## Run
Run scripts from the repository root:
```bash
python affinity-propagation/exercises/01_affinity_propagation_visualization.py
```

## Dataset
All exercises use generated datasets. No external dataset is required.

## Key Takeaway
Affinity Propagation identifies cluster representatives called exemplars through message passing. The number of clusters is determined by the data and the preference parameter rather than being specified directly.
