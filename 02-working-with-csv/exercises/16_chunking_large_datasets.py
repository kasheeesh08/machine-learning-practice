
import pandas as pd
from pathlib import Path

# Locate the data directory
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

# Read the CSV file in chunks of 5000 rows
dfs = pd.read_csv(
    DATA_DIR / "aug_train.csv",
    chunksize=5000
)

# Process each chunk individually
for chunk in dfs:
    print("Chunk shape:", chunk.shape)
