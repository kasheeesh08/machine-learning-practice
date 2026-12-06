
import pandas as pd
from pathlib import Path

# Locate the data directory
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

# Treat "Male" as a missing value
df = pd.read_csv(
    DATA_DIR / "aug_train.csv",
    na_values=["Male"]
)

print(df.head())

print("\nMissing values in each column:")
print(df.isnull().sum())

print("\nDataset shape:", df.shape)
