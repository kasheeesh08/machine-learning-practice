# Clustering Evaluation Metrics

## Overview
This topic covers internal evaluation metrics used to assess the quality of clustering results without requiring ground-truth labels.

## Metrics Covered
1. Silhouette Score — higher is generally better.
2. Davies-Bouldin Index — lower is generally better.
3. Calinski-Harabasz Index — higher is generally better.

## Exercises
1. Calculate and visualize Silhouette Scores.
2. Evaluate clusters using the Davies-Bouldin Index.
3. Compare cluster counts using the Calinski-Harabasz Index.
4. Compare K-Means, Agglomerative Clustering, and DBSCAN using all three metrics.

## Dependencies
```bash
python -m pip install numpy pandas matplotlib scikit-learn
```

## Important Notes
- These are internal clustering evaluation metrics.
- They do not require ground-truth labels.
- Metric values should be interpreted together rather than relying on just one score.
- DBSCAN noise points require special consideration during metric calculations.
