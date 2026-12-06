
import pandas as pd
from pathlib import Path

# Get the project directory
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

# Load the dataset
df = pd.read_csv(DATA_DIR / "train.csv")

# Find duplicate rows
duplicates = df.duplicated()

# Count duplicate rows
print("Total duplicate rows:", duplicates.sum())

# Display duplicate records
print("\nDuplicate records:")
print(df[duplicates])
