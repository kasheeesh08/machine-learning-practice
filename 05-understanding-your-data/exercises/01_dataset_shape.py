
import pandas as pd
from pathlib import Path

# Get the project directory
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

# Load the dataset
df = pd.read_csv(DATA_DIR / "train.csv")

# Check dataset dimensions
print("Dataset shape:", df.shape)

# Display rows and columns separately
print("Number of rows:", df.shape[0])
print("Number of columns:", df.shape[1])
