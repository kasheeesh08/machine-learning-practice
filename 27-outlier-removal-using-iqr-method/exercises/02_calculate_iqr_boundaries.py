
import pandas as pd

# Load the dataset
df = pd.read_csv(
    "27-outlier-removal-using-iqr-method/placement.csv"
)

# Calculate the 25th and 75th percentiles
percentile25 = df["placement_exam_marks"].quantile(0.25)
percentile75 = df["placement_exam_marks"].quantile(0.75)

print("25th Percentile:", percentile25)
print("75th Percentile:", percentile75)

# Calculate the Interquartile Range
iqr = percentile75 - percentile25

print("\nInterquartile Range:", iqr)

# Calculate upper and lower limits
upper_limit = percentile75 + 1.5 * iqr
lower_limit = percentile25 - 1.5 * iqr

print("\nUpper limit:", upper_limit)
print("Lower limit:", lower_limit)
