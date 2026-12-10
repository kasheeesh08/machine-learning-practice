# Day 32 – Binning and Binarization

This folder contains practical implementations of binning and binarization techniques using the Titanic dataset.

## Topics Covered

### Binning
1. Loading and exploring the dataset
2. Baseline Decision Tree classifier
3. Quantile-based binning using KBinsDiscretizer
4. Decision Tree with binned features
5. Experimenting with different binning strategies

### Binarization
6. Preparing data and creating a family feature
7. Baseline Decision Tree before binarization
8. Applying Binarizer to the family feature

## Folder Structure

```text
17-binning-and-binarization/
├── exercises/
│   ├── 01_load_and_explore_dataset.py
│   ├── 02_baseline_decision_tree.py
│   ├── 03_quantile_based_binning.py
│   ├── 04_decision_tree_with_binned_features.py
│   ├── 05_experiment_with_binning_strategies.py
│   ├── 06_prepare_data_for_binarization.py
│   ├── 07_baseline_decision_tree_before_binarization.py
│   └── 08_apply_binarization.py
├── reference/
│   ├── day32.ipynb
│   ├── binarization.ipynb
│   └── readme.md
├── train.csv
└── README.md
```

## Requirements

Install the required libraries:

```bash
pip install pandas numpy matplotlib scikit-learn
```

## Running an Exercise

Run commands from the repository root:

```bash
python .\17-binning-and-binarization\exercises\01_load_and_explore_dataset.py
```

Change the filename to run another exercise.

## Dataset

The exercises use the Titanic training dataset (`train.csv`).

## Learning Objectives

- Understand numerical feature binning.
- Explore uniform, quantile, and K-Means binning strategies.
- Apply KBinsDiscretizer.
- Understand binary feature transformation using Binarizer.
- Compare model performance before and after transformations.
