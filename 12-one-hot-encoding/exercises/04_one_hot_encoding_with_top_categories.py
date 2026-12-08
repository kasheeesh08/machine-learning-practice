
import pandas as pd
from pathlib import Path

# Load dataset
BASE_DIR = Path(__file__).resolve().parent.parent
df = pd.read_csv(BASE_DIR / "cars.csv")

# Count occurrences of each brand
counts = df["brand"].value_counts()

print("Brand frequency:")
print(counts)

# Count unique brands
print("\nNumber of unique brands:", df["brand"].nunique())

# Set frequency threshold
threshold = 100

# Identify brands occurring 100 times or fewer
repl = counts[counts <= threshold].index

print("\nBrands grouped as uncommon:")
print(list(repl))

# Replace less frequent brands with 'uncommon'
df["brand"] = df["brand"].replace(repl, "uncommon")

# Apply One-Hot Encoding
encoded_brands = pd.get_dummies(df["brand"])

print("\nOne-Hot Encoded Brands (5 random rows):")
print(encoded_brands.sample(5, random_state=42))

print("\nNumber of columns after encoding:", encoded_brands.shape[1])
