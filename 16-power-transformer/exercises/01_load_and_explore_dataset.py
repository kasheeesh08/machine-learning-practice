
import pandas as pd

# Load the concrete strength dataset
df = pd.read_csv("16-power-transformer/concrete_data.csv")

# Display the first five rows
print("First five rows:")
print(df.head())

# Check dataset dimensions
print("\nDataset shape:")
print(df.shape)

# Check missing values
print("\nMissing values:")
print(df.isnull().sum())

# Generate descriptive statistics
print("\nDescriptive statistics:")
print(df.describe())

# Separate features and target
X = df.drop(columns=["Strength"])
y = df["Strength"]

print("\nFeature columns:")
print(X.columns.tolist())

print("\nTarget column: Strength")
print("Features shape:", X.shape)
print("Target shape:", y.shape)
