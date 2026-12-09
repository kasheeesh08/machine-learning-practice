# Day 30 - Function Transformer

This practical explores mathematical transformations of numerical features using Scikit-learn.

## Dataset

- File: `train.csv`
- Dataset: Titanic passenger records
- Features: `Age`, `Fare`
- Target: `Survived`

## Exercises

| File | Description |
|---|---|
| `01_feature_distribution_and_baseline.py` | Explore feature distributions using PDF and Q-Q plots and evaluate baseline models. |
| `02_log_transformation.py` | Apply Log Transformation using FunctionTransformer and compare model performance. |
| `03_column_transformer_and_custom_functions.py` | Apply selective transformations using ColumnTransformer and experiment with custom mathematical functions. |

## Key Concepts

- **PDF (Probability Density Function):** Visualizes the distribution of a numerical feature.
- **Q-Q Plot:** Compares a feature distribution with a theoretical normal distribution.
- **FunctionTransformer:** Applies mathematical functions to features.
- **Log Transformation:** Uses logarithms to reduce right skewness.
- **ColumnTransformer:** Applies transformations to selected columns.
- **Cross-validation:** Evaluates model performance across multiple data splits.
- **Custom Transformations:** Allows mathematical functions such as sine to be applied to features.

## Running the Exercises

Run these commands from the repository root:

```powershell
python .\15-function-transformer\exercises\01_feature_distribution_and_baseline.py
python .\15-function-transformer\exercises\02_log_transformation.py
python .\15-function-transformer\exercises\03_column_transformer_and_custom_functions.py
```

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- SciPy
- Scikit-learn

## Reference Materials

The `reference/` directory contains the original Day 30 Jupyter notebook and course README.
