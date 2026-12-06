
import pandas as pd
from pathlib import Path

# Get the project directory
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

# Read the JSON file
df = pd.read_json(DATA_DIR / "train.json")

# Display the data
print(df.head())

print("\nDataset shape:", df.shape)

print("\nDataset information:")
df.info()
