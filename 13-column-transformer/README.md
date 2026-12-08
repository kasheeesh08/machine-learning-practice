# Day 28 - Column Transformer

This practical covers preprocessing multiple types of features using Scikit-learn.

## Dataset

- File: `covid_toy.csv`
- Input features: age, gender, fever, cough, city
- Target: has_covid

## Exercises

| File | Description |
|---|---|
| `01_manual_column_transformations.py` | Apply individual transformations manually and combine their outputs. |
| `02_column_transformer.py` | Apply multiple preprocessing transformations using ColumnTransformer. |

## Key Concepts

- **SimpleImputer:** Handles missing values in numerical features.
- **OrdinalEncoder:** Converts ordered categorical values into numerical values.
- **OneHotEncoder:** Converts categorical values into binary columns.
- **ColumnTransformer:** Applies different transformations to selected columns.
- **Passthrough:** Keeps selected columns unchanged.
- **Data Leakage:** Fit preprocessing transformations on training data and apply them to testing data.

## Running the Exercises

Run from the repository root:

```powershell
python .\13-column-transformer\exercises\01_manual_column_transformations.py
python .\13-column-transformer\exercises\02_column_transformer.py
```

## Reference Materials

The `reference/` folder contains the original Day 28 Jupyter notebook and course README.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
