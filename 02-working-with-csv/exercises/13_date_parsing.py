
import pandas as pd
from pathlib import Path

# Locate the data directory
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

# Read CSV and parse the date column
df = pd.read_csv(
    DATA_DIR / "IPL Matches 2008-2020.csv",
    parse_dates=["date"]
)

print(df.head())

print("\nDataset information:")
df.info()

print("\nDate column data type:")
print(df["date"].dtype)
