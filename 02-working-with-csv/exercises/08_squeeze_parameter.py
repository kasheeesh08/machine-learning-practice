
import pandas as pd
from pathlib import Path

# Locate the data directory
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

# Read only one column
df = pd.read_csv(
    DATA_DIR / "aug_train.csv",
    usecols=["gender"]
)

# Convert single-column DataFrame into a Series
series = df.squeeze("columns")

print(series.head())

print("\nOriginal object type:", type(df))
print("After squeeze:", type(series))

print("\nSeries shape:", series.shape)
