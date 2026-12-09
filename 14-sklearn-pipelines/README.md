# Day 29 - Scikit-learn Pipelines

This practical explores building machine learning workflows using Scikit-learn Pipelines with the Titanic dataset.

## Dataset

- File: `train.csv`
- Dataset: Titanic passenger records
- Target: `Survived`
- Task: Binary classification

## Exercises

| File | Description |
|---|---|
| `01_titanic_without_pipeline.py` | Train a Decision Tree classifier using manually applied preprocessing steps. |
| `02_titanic_using_pipeline.py` | Combine preprocessing, feature selection and classification using Pipeline and ColumnTransformer. |
| `03_predict_without_pipeline.py` | Load saved encoders and classifier to predict passenger survival manually. |
| `04_predict_using_pipeline.py` | Make predictions directly using a saved Scikit-learn Pipeline. |

## Key Concepts

- **Pipeline:** Chains preprocessing and model training into one workflow.
- **ColumnTransformer:** Applies different transformations to selected columns.
- **SimpleImputer:** Handles missing values.
- **OneHotEncoder:** Converts categorical features into numerical columns.
- **MinMaxScaler:** Scales numerical features.
- **SelectKBest:** Selects important features using a scoring function.
- **Cross-validation:** Evaluates model performance across multiple data splits.
- **GridSearchCV:** Searches for the best model hyperparameters.
- **Pickle:** Saves and loads trained Python objects.

## Running the Exercises

Run these commands from the repository root:

```powershell
python .\14-sklearn-pipelines\exercises\01_titanic_without_pipeline.py
python .\14-sklearn-pipelines\exercises\02_titanic_using_pipeline.py
python .\14-sklearn-pipelines\exercises\03_predict_without_pipeline.py
python .\14-sklearn-pipelines\exercises\04_predict_using_pipeline.py
```

**Note:** Run Exercise 1 before Exercise 3, and Exercise 2 before Exercise 4. The prediction exercises require the corresponding saved model files.

## Generated Model Files

The training exercises generate model files inside the `models/` directory:

- `clf.pkl`
- `ohe_sex.pkl`
- `ohe_embarked.pkl`
- `pipe.pkl`

## Reference Materials

The `reference/` directory contains the original course notebooks, README files and supplied model reference files.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Pickle
