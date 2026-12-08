
import pandas as pd
from pathlib import Path

# Load dataset
BASE_DIR = Path(__file__).resolve().parent.parent
df = pd.read_csv(BASE_DIR / "cars.csv")

print("Original Dataset:")
print(df.head())

# Apply K-1 One-Hot Encoding
df_encoded = pd.get_dummies(
    df,
    columns=["fuel", "owner"],
    drop_first=True
)

print("\nDataset after K-1 One-Hot Encoding:")
print(df_encoded.head())

print("\nOriginal Columns:")
print(df.columns.tolist())

print("\nEncoded Columns:")
print(df_encoded.columns.tolist())

print("\nOriginal Shape:", df.shape)
print("Encoded Shape:", df_encoded.shape)
