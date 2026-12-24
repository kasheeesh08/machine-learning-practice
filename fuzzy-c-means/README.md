# Fuzzy C-Means Clustering

## Overview
Fuzzy C-Means is a soft clustering algorithm in which each data point can belong to multiple clusters with different membership values.

## Key Concepts
- Soft clustering vs hard clustering
- Membership matrix
- Cluster centres
- Fuzziness parameter (m)
- Fuzzy Partition Coefficient (FPC)
- Membership-based cluster assignment

## Exercises
1. Basic Fuzzy C-Means visualization
2. Understanding the membership matrix
3. Experimenting with the fuzziness parameter
4. Comparing K-Means and Fuzzy C-Means

## Dependencies
```bash
python -m pip install numpy pandas matplotlib scikit-learn scikit-fuzzy
```

## Important Note
The scikit-fuzzy `cmeans()` function expects input shaped as `(features, samples)`. Therefore, transpose the usual scikit-learn dataset before passing it to the function.
