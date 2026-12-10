
import pandas as pd

# Load dataset
df = pd.read_csv("20-complete-case-analysis/data_science_job.csv")

# Display first five rows
print("First five rows:")
print(df.head())

# Calculate percentage of missing values
print("\nMissing values percentage:")
print(df.isnull().mean() * 100)

# Check dataset dimensions
print("\nDataset shape:")
print(df.shape)

# Select columns with less than 5% but greater than 0% missing values
cols = [
    var for var in df.columns
    if 0 < df[var].isnull().mean() < 0.05
]

print("\nColumns with less than 5% missing values:")
print(cols)

# Display sample records from selected columns
print("\nSample records:")
print(df[cols].sample(5))

# Explore education level distribution
print("\nEducation level counts:")
print(df["education_level"].value_counts())
