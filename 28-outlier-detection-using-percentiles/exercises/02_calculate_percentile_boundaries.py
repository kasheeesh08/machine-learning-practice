
import pandas as pd

# Load the dataset
df = pd.read_csv(
    "28-outlier-detection-using-percentiles/weight-height.csv"
)

# Calculate the 99th percentile (upper limit)
upper_limit = df["Height"].quantile(0.99)

# Calculate the 1st percentile (lower limit)
lower_limit = df["Height"].quantile(0.01)

print("99th Percentile (Upper Limit):", upper_limit)
print("1st Percentile (Lower Limit):", lower_limit)
