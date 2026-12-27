# Anomaly Detection

## Overview
Anomaly detection identifies observations that differ substantially from the majority of the data. These exercises use synthetic datasets so they can run without external files.

## Exercises
1. `01_isolation_forest.py` — detect unusual observations by recursively isolating points.
2. `02_local_outlier_factor.py` — identify points with unusually low local density compared with their neighbours.
3. `03_one_class_svm.py` — learn a boundary around typical observations and flag points outside it.
4. `04_compare_anomaly_detectors.py` — compare the three methods on the same dataset.

## Key concepts
- Inlier versus outlier
- Contamination: expected/provided proportion of anomalies
- Isolation Forest: isolation path length
- LOF: local density relative to neighbours
- One-Class SVM: learned decision boundary
- Prediction convention in scikit-learn: `1` means inlier and `-1` means outlier

## Install dependencies
```powershell
python -m pip install numpy pandas matplotlib scikit-learn
```

## Run from the repository root
```powershell
python .\anomaly-detection\exercises\01_isolation_forest.py
python .\anomaly-detection\exercises\02_local_outlier_factor.py
python .\anomaly-detection\exercises\03_one_class_svm.py
python .\anomaly-detection\exercises\04_compare_anomaly_detectors.py
```

## Important notes
- `contamination` and `nu` influence how many observations are flagged; they are not universally correct defaults.
- Scale features when their units or ranges differ, especially for distance- and boundary-based methods.
- LOF defaults to novelty detection being disabled; these exercises use `fit_predict` on the same data. For predicting on unseen data, set `novelty=True` and use `fit` followed by `predict`.
- Without labelled ground truth, detected anomalies cannot automatically be called true errors or fraud. Investigate them in context.
