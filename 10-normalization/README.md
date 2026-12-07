# Day 25 – Normalization

This practical covers feature normalization using **MinMaxScaler** from Scikit-learn.

## Dataset

- **File:** `wine_data.csv`
- **Features:** Alcohol, Malic acid
- **Target:** Class label
- **Total records:** 178

## Practical Exercises

| File | Description |
|---|---|
| `01_load_and_explore_dataset.py` | Load the wine dataset, inspect its structure and visualize feature distributions. |
| `02_train_test_split_and_minmax_scaler.py` | Split the dataset and apply MinMaxScaler to the training and testing features. |
| `03_visualize_before_and_after_normalization.py` | Compare feature distributions and scatter plots before and after normalization. |

## Key Concepts

- **Normalization:** Rescales feature values to a common range.
- **MinMaxScaler:** Scales values using the minimum and maximum values of each feature.
- **Train-test split:** Separates data into training and testing sets.
- **Data leakage prevention:** Fit the scaler on training data, then use it to transform both training and testing data.

## Running the Exercises

Run the scripts from the repository root:

```bash
python .\10-normalization\exercises\01_load_and_explore_dataset.py
python .\10-normalization\exercises\02_train_test_split_and_minmax_scaler.py
python .\10-normalization\exercises\03_visualize_before_and_after_normalization.py
```

## Reference Materials

The `reference/` directory contains the original Day 25 Jupyter notebook and course-provided README.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
