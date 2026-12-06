
import pandas as pd
from pathlib import Path

# Get the project directory
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

# Load the dataset
df = pd.read_csv(DATA_DIR / "train.csv")

# Count missing values in each column
missing_values = df.isnull().sum()

print("Missing values in each column:")
print(missing_values)

# Calculate total missing values
print("\nTotal missing values:", df.isnull().sum().sum())
