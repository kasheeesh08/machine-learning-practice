
import pandas as pd
from pathlib import Path

# Locate the data directory
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

# Load only the selected columns
df = pd.read_csv(
    DATA_DIR / "aug_train.csv",
    usecols=["enrollee_id", "gender", "education_level"]
)

print(df.head())

print("\nDataset shape:", df.shape)

print("\nSelected columns:")
print(df.columns.tolist())
