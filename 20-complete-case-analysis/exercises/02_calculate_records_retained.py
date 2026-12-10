
import pandas as pd

# Load dataset
df = pd.read_csv("20-complete-case-analysis/data_science_job.csv")

# Select columns with less than 5% but greater than 0% missing values
cols = [
    var for var in df.columns
    if 0 < df[var].isnull().mean() < 0.05
]

# Calculate percentage of records retained
retained_percentage = len(df[cols].dropna()) / len(df) * 100

print("Original dataset shape:", df.shape)

print("\nSelected columns:")
print(cols)

print("\nPercentage of records retained after CCA:")
print(retained_percentage, "%")

# Apply Complete Case Analysis
new_df = df[cols].dropna()

# Compare dataset dimensions
print("\nOriginal dataset shape:", df.shape)
print("Dataset shape after CCA:", new_df.shape)
