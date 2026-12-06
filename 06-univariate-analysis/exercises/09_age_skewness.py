
import pandas as pd
from pathlib import Path

# Get project directory
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

# Load dataset
df = pd.read_csv(DATA_DIR / "train.csv")

# Calculate skewness
age_skewness = df["Age"].skew()

print("Skewness of passenger ages:", age_skewness)
