
import pandas as pd
from pathlib import Path

# Get the project directory
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

# Load the dataset
df = pd.read_csv(DATA_DIR / "train.csv")

# Display 5 random rows
print("Random sample of 5 rows:")
print(df.sample(5))
