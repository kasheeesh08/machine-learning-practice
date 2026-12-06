
import pandas as pd
from pathlib import Path

# Locate the data directory
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

# Use enrollee_id as the DataFrame index
df = pd.read_csv(
    DATA_DIR / "aug_train.csv",
    index_col="enrollee_id"
)

print(df.head())

print("\nDataset shape:", df.shape)

print("\nIndex name:", df.index.name)

print("\nFirst five index values:")
print(df.index[:5])
