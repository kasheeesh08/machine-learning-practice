
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset
df = pd.read_csv(
    "28-outlier-detection-using-percentiles/weight-height.csv"
)

# Calculate percentile boundaries
upper_limit = df["Height"].quantile(0.99)
lower_limit = df["Height"].quantile(0.01)

print("Upper limit:", upper_limit)
print("Lower limit:", lower_limit)

# Trim outliers
new_df = df[
    (df["Height"] <= upper_limit) &
    (df["Height"] >= lower_limit)
]

# Compare dataset dimensions
print("\nOriginal dataset shape:", df.shape)
print("Dataset shape after trimming:", new_df.shape)

# Compare descriptive statistics
print("\nHeight statistics before trimming:")
print(df["Height"].describe())

print("\nHeight statistics after trimming:")
print(new_df["Height"].describe())

# Compare distributions
plt.figure(figsize=(14, 5))

plt.subplot(1, 2, 1)
sns.histplot(new_df["Height"], kde=True)
plt.title("Height Distribution After Trimming")

plt.subplot(1, 2, 2)
sns.boxplot(x=new_df["Height"])
plt.title("Height Boxplot After Trimming")

plt.tight_layout()
plt.show()
