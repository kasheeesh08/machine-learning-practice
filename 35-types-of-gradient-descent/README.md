# Day 52: Types of Gradient Descent

## Overview

This folder contains practical exercises on the three major types of Gradient Descent, following the Day 52 CampusX reference notebooks.

The exercises use the Diabetes dataset and synthetic regression data to understand how different Gradient Descent approaches update model parameters.

## Concepts Covered

- Batch Gradient Descent
- Stochastic Gradient Descent (SGD)
- Mini-Batch Gradient Descent
- Cost Function
- Gradient Calculation
- Learning Rate
- Epochs
- Parameter Updates
- Random Sampling
- Batch Size
- Learning Rate Decay
- Contour Plot Visualization
- Custom Regression Classes
- Scikit-learn SGDRegressor
- Incremental learning with `partial_fit()`

## Folder Structure

```text
35-types-of-gradient-descent/
├── exercises/
│   ├── 01_batch_gradient_descent.py
│   ├── 02_stochastic_gradient_descent_visualization.py
│   ├── 03_stochastic_gradient_descent_from_scratch.py
│   └── 04_mini_batch_gradient_descent_from_scratch.py
├── reference/
│   ├── batch-gradient-descent.ipynb
│   ├── stochastic-gradient-descent-animation.ipynb
│   ├── stochastic-gradient-descent-from-scratch.ipynb
│   ├── mini-batch-gradient-descent-from-scratch.ipynb
│   ├── readme.md
│   ├── mini_batch_contour_plot.gif
│   ├── stochastic_animation_contour_plot.gif
│   ├── stochastic_animation_cost_plot.gif
│   └── stochastic_animation_line_plot.gif
└── README.md
```

## Exercises

| No. | Exercise | Description |
|---|---|---|
| 01 | Batch Gradient Descent | Implement Batch GD using the complete training dataset for each update. |
| 02 | SGD Visualization | Visualize parameter updates, cost, learning-rate decay, and the contour path. |
| 03 | SGD From Scratch | Implement a custom SGDRegressor and compare it with Scikit-learn. |
| 04 | Mini-Batch GD From Scratch | Implement mini-batch updates and compare with a partial_fit() workflow. |

## Types of Gradient Descent

### 1. Batch Gradient Descent

Uses the entire training dataset to calculate gradients for every parameter update.

### 2. Stochastic Gradient Descent

Uses one randomly selected training observation for each parameter update.

### 3. Mini-Batch Gradient Descent

Uses a small group of training observations for each parameter update.

## Comparison

| Feature | Batch GD | Stochastic GD | Mini-Batch GD |
|---|---|---|---|
| Data per update | Entire dataset | One observation | Small batch |
| Update behavior | Smoother | Noisier | Moderately noisy |
| Computation per update | Higher | Lower | Moderate |
| Memory requirement | Higher | Lower | Moderate |

## Important Formula

Parameter update:

New parameter = Old parameter - Learning Rate × Gradient

The gradient indicates how the cost changes with respect to a model parameter.

## Dataset

No external CSV is required.

- The Diabetes dataset is loaded using Scikit-learn's `load_diabetes()`.
- Synthetic data is generated using `make_regression()`.

## Running an Exercise

Run commands from the repository root:

```powershell
python .\35-types-of-gradient-descent\exercises\01_batch_gradient_descent.py
```

Replace the filename to execute another exercise.

## Reference Material

The four original notebooks, reference readme, and visualization GIFs are stored in the `reference/` folder.

## Implementation Note

The custom Mini-Batch implementation averages both coefficient and intercept gradients over each batch. This keeps the update scale consistent with batch size.

---

*Part of my Machine Learning practice journey following the CampusX 100 Days of Machine Learning playlist.*