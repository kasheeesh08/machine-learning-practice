
import pandas as pd
from pathlib import Path

# Locate the data directory
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

# Read CSV with a specified data type
df = pd.read_csv(
    DATA_DIR / "aug_train.csv",
    dtype={"enrollee_id": "int32"}
)

print(df.head())

print("\nDataset shape:", df.shape)

print("\nData types:")
print(df.dtypes)

print("\nData type of enrollee_id:")
print(df["enrollee_id"].dtype)
