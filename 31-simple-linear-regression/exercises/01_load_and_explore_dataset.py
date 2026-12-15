
import pandas as pd
import matplotlib.pyplot as plt

# Load the dataset
df = pd.read_csv(
    "31-simple-linear-regression/placement.csv"
)

# Display first five records
print("First five records:")
print(df.head())

# Check dataset dimensions
print("\nDataset shape:")
print(df.shape)

# Descriptive statistics
print("\nDataset statistics:")
print(df.describe())

# Check column information
print("\nDataset information:")
print(df.info())

# Visualize CGPA against package
plt.figure(figsize=(8, 5))

plt.scatter(df["cgpa"], df["package"])

plt.xlabel("CGPA")
plt.ylabel("Package (in LPA)")
plt.title("CGPA vs Package")

plt.show()
