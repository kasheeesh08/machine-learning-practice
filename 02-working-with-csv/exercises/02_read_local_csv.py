
import pandas as pd
from pathlib import Path

# Get the project directory
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

# Read the CSV file
df = pd.read_csv(DATA_DIR / "aug_train.csv")

# Display first 5 rows
print(df.head())

# Display dataset dimensions
print("\nDataset shape:", df.shape)

# Display dataset information
print("\nDataset information:")
df.info()
