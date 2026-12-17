# Day 51: Gradient Descent

## Overview

This folder contains practical exercises on Gradient Descent, following the Day 51 CampusX reference notebooks.

The exercises explore how Gradient Descent optimizes the parameters of a Linear Regression model by minimizing its cost function.

## Concepts Covered

- Gradient Descent
- Cost Function
- Mean Squared Error
- Slope and Intercept
- Partial Derivatives
- Gradient Calculation
- Learning Rate
- Epochs and Iterations
- Batch Gradient Descent
- Cost Function Visualization
- Contour Plots
- 3D Cost Surfaces
- Gradient Descent from Scratch
- Custom GDRegressor Class

## Folder Structure

```text
34-gradient-descent/
├── exercises/
│   ├── 01_gradient_descent_step_by_step.py
│   ├── 02_gradient_descent_only_intercept.py
│   ├── 03_gradient_descent_both_parameters.py
│   ├── 04_visualize_3d_cost_function.py
│   └── 05_gradient_descent_regressor_from_scratch.py
├── reference/
│   ├── gradient_descent_step_by_step.ipynb
│   ├── gradient-descent-animation(onlyb).ipynb
│   ├── gradient-descent-animation(both-m-and-b).ipynb
│   ├── gradient-descent-3d.ipynb
│   ├── gradient-descent-code-from-scratch.ipynb
│   ├── readme.md
│   ├── animation.gif
│   ├── animation1.gif
│   ├── animation2.gif
│   ├── animation3.gif
│   ├── animation4.gif
│   ├── animation5.gif
│   ├── animation6.gif
│   ├── animation7.gif
│   ├── animation8.gif
│   ├── animation9.gif
│   ├── cost_function.html
│   └── cost_function2.html
└── README.md
```

## Exercises

| No. | Exercise | Description |
|---|---|---|
| 01 | Gradient Descent Step by Step | Manually update the intercept while keeping the slope fixed. |
| 02 | Gradient Descent with Fixed Slope | Optimize the intercept over multiple epochs. |
| 03 | Gradient Descent with Both Parameters | Update slope and intercept together. |
| 04 | 3D Cost Function Visualization | Visualize the cost surface and Gradient Descent path. |
| 05 | Gradient Descent Regressor from Scratch | Implement a custom GDRegressor class. |

## Important Formulas

**Linear Regression**

y = mx + b

**Gradient for intercept**

∂Cost/∂b = -2 Σ(y - mx - b)

**Gradient for slope**

∂Cost/∂m = -2 Σ((y - mx - b)x)

**Parameter update**

New parameter = Old parameter - Learning Rate × Gradient

## Important Terms

- **Cost Function:** Measures prediction error.
- **Gradient:** Indicates the direction and rate of change of the cost.
- **Learning Rate:** Controls the size of each update.
- **Epoch:** One complete pass through the training dataset.
- **Convergence:** When updates approach a minimum of the cost function.

## Dataset

No external dataset is required. The exercises generate synthetic regression data using Scikit-learn's `make_regression()` function.

## Running an Exercise

Run commands from the repository root:

```powershell
python .\34-gradient-descent\exercises\01_gradient_descent_step_by_step.py
```

Replace the filename to run another exercise.

## Reference Material

The original five notebooks, animations, HTML visualizations, and accompanying readme are available in the `reference/` folder.

---

*Part of my Machine Learning practice journey following the CampusX 100 Days of Machine Learning playlist.*