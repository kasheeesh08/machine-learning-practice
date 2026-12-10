
import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("20-complete-case-analysis/data_science_job.csv")

# Select columns with less than 5% but greater than 0% missing values
cols = [
    var for var in df.columns
    if 0 < df[var].isnull().mean() < 0.05
]

# Apply Complete Case Analysis
new_df = df[cols].dropna()

print("Dataset shape after CCA:", new_df.shape)

# Plot histograms of all selected columns
new_df.hist(
    bins=50,
    density=True,
    figsize=(12, 12)
)

plt.tight_layout()
plt.show()
