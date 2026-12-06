
import pandas as pd
from pathlib import Path

# Locate the data directory
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

# Read CSV using Latin-1 encoding
df = pd.read_csv(
    DATA_DIR / "zomato.csv",
    encoding="latin-1"
)

print(df.head())

print("\nDataset shape:", df.shape)

print("\nColumn names:")
print(df.columns.tolist())
