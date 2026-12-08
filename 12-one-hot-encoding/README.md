# Day 27 - One-Hot Encoding

This practical covers different techniques for encoding categorical data into numerical values.

## Dataset

- File: `cars.csv`
- Dataset contains information about used cars.
- Categorical features include `fuel`, `owner`, and `brand`.

## Exercises

| File | Description |
|---|---|
| `01_one_hot_encoding_using_pandas.py` | One-Hot Encoding using Pandas get_dummies(). |
| `02_k_minus_1_one_hot_encoding.py` | K-1 One-Hot Encoding using drop_first=True. |
| `03_one_hot_encoding_using_sklearn.py` | One-Hot Encoding using Scikit-learn OneHotEncoder. |
| `04_one_hot_encoding_with_top_categories.py` | Encoding frequent categories while grouping less frequent categories. |

## Key Concepts

- **One-Hot Encoding:** Converts categorical values into separate binary columns.
- **K-1 Encoding:** Drops one category to reduce redundant features.
- **OneHotEncoder:** Scikit-learn implementation of One-Hot Encoding.
- **Top Categories:** Retains frequent categories and groups less frequent ones.
- **handle_unknown:** Handles categories that were not encountered during training.

## Running the Exercises

Run from the repository root:

```powershell
python .\12-one-hot-encoding\exercises\01_one_hot_encoding_using_pandas.py
python .\12-one-hot-encoding\exercises\02_k_minus_1_one_hot_encoding.py
python .\12-one-hot-encoding\exercises\03_one_hot_encoding_using_sklearn.py
python .\12-one-hot-encoding\exercises\04_one_hot_encoding_with_top_categories.py
```

## Reference Materials

The `reference/` folder contains the original Day 27 Jupyter notebook and course README.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
