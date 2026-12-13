
import pandas as pd

# Load the dataset
df = pd.read_csv(
    "27-outlier-removal-using-iqr-method/placement.csv"
)

# Calculate IQR boundaries
percentile25 = df["placement_exam_marks"].quantile(0.25)
percentile75 = df["placement_exam_marks"].quantile(0.75)

iqr = percentile75 - percentile25

upper_limit = percentile75 + 1.5 * iqr
lower_limit = percentile25 - 1.5 * iqr

# Find upper outliers
upper_outliers = df[
    df["placement_exam_marks"] > upper_limit
]

print("Upper outliers:")
print(upper_outliers)
print("Number of upper outliers:", len(upper_outliers))

# Find lower outliers
lower_outliers = df[
    df["placement_exam_marks"] < lower_limit
]

print("\nLower outliers:")
print(lower_outliers)
print("Number of lower outliers:", len(lower_outliers))
