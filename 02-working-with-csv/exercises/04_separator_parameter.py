
import pandas as pd
from pathlib import Path

# Locate the data directory
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

# Read TSV file using tab as separator
df = pd.read_csv(
    DATA_DIR / "movie_titles_metadata.tsv",
    sep="\t",
    names=["sno", "name", "release_year", "rating", "votes", "genres"]
)

print(df.head())
print("\nDataset shape:", df.shape)
print("\nColumns:", df.columns.tolist())
