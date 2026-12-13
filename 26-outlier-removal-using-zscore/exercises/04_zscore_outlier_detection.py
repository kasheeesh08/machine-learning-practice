
import pandas as pd

# Load the dataset
df = pd.read_csv("26-outlier-removal-using-zscore/placement.csv")

# Calculate Z-scores for CGPA
df["cgpa_zscore"] = (
    (df["cgpa"] - df["cgpa"].mean()) / df["cgpa"].std()
)

print("Dataset with Z-scores:")
print(df.head())

# Identify upper outliers
upper_outliers = df[df["cgpa_zscore"] > 3]

print("\nUpper outliers:")
print(upper_outliers)

# Identify lower outliers
lower_outliers = df[df["cgpa_zscore"] < -3]

print("\nLower outliers:")
print(lower_outliers)

# Identify all outliers
outliers = df[
    (df["cgpa_zscore"] > 3) |
    (df["cgpa_zscore"] < -3)
]

print("\nAll outliers:")
print(outliers)
print("Number of outliers:", len(outliers))

# Trim outliers using Z-score
new_df = df[
    (df["cgpa_zscore"] < 3) &
    (df["cgpa_zscore"] > -3)
]

print("\nOriginal dataset shape:", df.shape)
print("Shape after trimming:", new_df.shape)
