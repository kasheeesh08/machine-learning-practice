
@'
# Day 26 - Ordinal Encoding

This practical covers categorical data encoding using Scikit-learn.

## Dataset

- File: `customer.csv`
- Features: `review`, `education`
- Target: `purchased`

## Exercises

| File | Description |
|---|---|
| `01_load_and_explore_dataset.py` | Load and explore the customer dataset. |
| `02_ordinal_encoding.py` | Encode ordered categorical input features using OrdinalEncoder. |
| `03_label_encoding.py` | Encode the target variable using LabelEncoder. |

## Key Concepts

- **Ordinal Encoding:** Converts categorical features into numerical values while maintaining their specified order.
- **OrdinalEncoder:** Encodes categorical input features.
- **LabelEncoder:** Converts target class labels into numerical values.
- **Category Mapping:** Assigns numerical values to categorical labels.

## Running the Exercises

Run these commands from the repository root:

```powershell
python .\11-ordinal-encoding\exercises\01_load_and_explore_dataset.py
python .\11-ordinal-encoding\exercises\02_ordinal_encoding.py
python .\11-ordinal-encoding\exercises\03_label_encoding.py
```

## Reference Materials

The `reference/` directory contains the original course notebook and README.

## Technologies Used

- Python
- Pandas
- Scikit-learn
'@ | Set-Content ".\11-ordinal-encoding\README.md"
