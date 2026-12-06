
import pandas as pd
from pathlib import Path

# Locate the data directory
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

# Read only the first 100 rows
df = pd.read_csv(
    DATA_DIR / "aug_train.csv",
    nrows=100
)

print(df.head())

print("\nDataset shape:", df.shape)

print("\nDataset information:")
df.info()
