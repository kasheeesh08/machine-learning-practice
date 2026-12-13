
import pandas as pd

# Load the dataset
df = pd.read_csv("26-outlier-removal-using-zscore/placement.csv")

# Calculate statistical measures for CGPA
mean = df["cgpa"].mean()
std = df["cgpa"].std()

print("Mean value of CGPA:", mean)
print("Standard deviation of CGPA:", std)
print("Minimum CGPA:", df["cgpa"].min())
print("Maximum CGPA:", df["cgpa"].max())

# Calculate the upper and lower boundaries
upper_limit = mean + 3 * std
lower_limit = mean - 3 * std

print("\nHighest allowed CGPA:", upper_limit)
print("Lowest allowed CGPA:", lower_limit)

# Identify outliers
outliers = df[
    (df["cgpa"] > upper_limit) |
    (df["cgpa"] < lower_limit)
]

print("\nOutlier records:")
print(outliers)

print("\nNumber of outliers:", len(outliers))