
import pandas as pd
from pathlib import Path

# Locate the data directory
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

# Path to the original notebook's dataset
file_path = DATA_DIR / "BX-Books.csv"

if not file_path.exists():
    print("BX-Books.csv is missing from the data directory.")
    print("Please add the original dataset to continue this exercise.")
else:
    df = pd.read_csv(
        file_path,
        sep=";",
        encoding="latin-1",
        on_bad_lines="skip"
    )

    print(df.head())
    print("\nDataset shape:", df.shape)
