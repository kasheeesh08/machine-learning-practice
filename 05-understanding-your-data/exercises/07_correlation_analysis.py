
import pandas as pd
from pathlib import Path

# Get the project directory
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

# Load the dataset
df = pd.read_csv(DATA_DIR / "train.csv")

# Calculate correlation with the target variable
correlation = df.corr(numeric_only=True)["Survived"]

print("Correlation with Survived:")
print(correlation)
