
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset
df = pd.read_csv(
    "28-outlier-detection-using-percentiles/weight-height.csv"
)

# Display the first five records
print("First five records:")
print(df.head())

# Check dataset dimensions
print("\nDataset shape:")
print(df.shape)

# Descriptive statistics of Height
print("\nHeight statistics:")
print(df["Height"].describe())

# Plot Height distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["Height"], kde=True)
plt.title("Distribution of Height")
plt.xlabel("Height")
plt.show()

# Boxplot of Height
plt.figure(figsize=(8, 4))
sns.boxplot(x=df["Height"])
plt.title("Boxplot of Height")
plt.show()
