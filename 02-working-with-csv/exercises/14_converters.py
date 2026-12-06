
import pandas as pd
from pathlib import Path

# Locate the data directory
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"


# Function to rename the team
def rename(name):
    if name == "Royal Challengers Bangalore":
        return "RCB"
    else:
        return name


# Read CSV and apply the converter to team1
df = pd.read_csv(
    DATA_DIR / "IPL Matches 2008-2020.csv",
    converters={"team1": rename}
)

print(df[["team1"]].head())

print("\nFirst 10 unique team names:")
print(df["team1"].unique()[:10])

print("\nDataset shape:", df.shape)
