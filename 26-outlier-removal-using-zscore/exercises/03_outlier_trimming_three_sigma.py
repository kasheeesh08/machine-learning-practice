
import pandas as pd

# Load the dataset
df = pd.read_csv("26-outlier-removal-using-zscore/placement.csv")

# Calculate the 3-sigma boundaries
mean = df["cgpa"].mean()
std = df["cgpa"].std()

upper_limit = mean + 3 * std
lower_limit = mean - 3 * std

print("Upper limit:", upper_limit)
print("Lower limit:", lower_limit)

# Identify outliers
outliers = df[
    (df["cgpa"] > upper_limit) |
    (df["cgpa"] < lower_limit)
]

print("\nOutliers before trimming:")
print(outliers)
print("Number of outliers:", len(outliers))

# Trim outliers
new_df = df[
    (df["cgpa"] < upper_limit) &
    (df["cgpa"] > lower_limit)
]

print("\nOriginal dataset shape:", df.shape)
print("Dataset shape after trimming:", new_df.shape)

print("\nCGPA statistics after trimming:")
print(new_df["cgpa"].describe())
