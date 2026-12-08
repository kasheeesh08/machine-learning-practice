
import pandas as pd
from pathlib import Path

# Locate the dataset
BASE_DIR = Path(__file__).resolve().parent.parent
df = pd.read_csv(BASE_DIR / "customer.csv")

# Display a random sample
print("Random sample:")
print(df.sample(5, random_state=0))

# Remove age and gender columns
df = df.iloc[:, 2:]

# Display the remaining dataset
print("\nDataset after removing age and gender:")
print(df.head())

# Display dataset information
print("\nDataset shape:", df.shape)
print("\nColumn names:", df.columns.tolist())

print("\nDataset information:")
df.info()

print("\nUnique values in each column:")
for column in df.columns:
    print(f"{column}: {df[column].unique()}")

