
import pandas as pd
from pathlib import Path

# Load dataset
BASE_DIR = Path(__file__).resolve().parent.parent
df = pd.read_csv(BASE_DIR / "cars.csv")

# Display first five rows
print("Original Dataset:")
print(df.head())

# Check owner distribution
print("\nOwner Value Counts:")
print(df["owner"].value_counts())

# Apply One-Hot Encoding using Pandas
df_encoded = pd.get_dummies(
    df,
    columns=["fuel", "owner"]
)

print("\nDataset after One-Hot Encoding:")
print(df_encoded.head())

# Display resulting columns
print("\nEncoded Dataset Columns:")
print(df_encoded.columns.tolist())

print("\nOriginal Shape:", df.shape)
print("Encoded Shape:", df_encoded.shape)
