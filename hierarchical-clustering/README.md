# Hierarchical Clustering

## Topics Covered
- Unsupervised Learning
- Hierarchical Clustering
- Agglomerative Clustering
- Divisive Clustering
- Dendrograms
- Euclidean Distance
- Linkage Methods
- Ward Linkage
- Silhouette Score

## Exercises

1. `01_dendrogram_visualization.py` — Visualize hierarchical clustering using a dendrogram.
2. `02_agglomerative_clustering.py` — Apply Agglomerative Clustering.
3. `03_compare_linkage_methods.py` — Compare single, complete, average and Ward linkage.
4. `04_silhouette_score.py` — Evaluate different cluster counts using Silhouette Score.

## Dataset

Synthetic datasets generated using `sklearn.datasets.make_blobs`.

No external dataset is required.

## Key Concepts

- **Agglomerative Clustering:** Bottom-up clustering that repeatedly merges the closest clusters.
- **Dendrogram:** A tree-like visualization of the merging process.
- **Linkage:** The method used to calculate distances between clusters.
- **Ward Linkage:** Minimizes the increase in within-cluster variance.
- **Silhouette Score:** Measures cluster cohesion and separation.

## Libraries
- NumPy
- Matplotlib
- Scikit-learn
- SciPy