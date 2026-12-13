
import numpy as np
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

# Cap outliers using Winsorization
df["Height"] = np.where(
    df["Height"] >= upper_limit,
    upper_limit,
    np.where(
        df["Height"] <= lower_limit,
        lower_limit,
        df["Height"]
    )
)

# Check dataset shape
print("\nDataset shape after capping:")
print(df.shape)

# Display updated statistics
print("\nHeight statistics after capping:")
print(df["Height"].describe())

# Plot distribution after capping
plt.figure(figsize=(8, 5))
sns.histplot(df["Height"], kde=True)
plt.title("Height Distribution After Capping")
plt.show()

# Plot boxplot after capping
plt.figure(figsize=(8, 4))
sns.boxplot(x=df["Height"])
plt.title("Height Boxplot After Capping")
plt.show()
