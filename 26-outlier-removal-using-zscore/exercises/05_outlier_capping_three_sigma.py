
import numpy as np
import pandas as pd

# Load the dataset
df = pd.read_csv("26-outlier-removal-using-zscore/placement.csv")

# Calculate upper and lower limits
upper_limit = df["cgpa"].mean() + 3 * df["cgpa"].std()
lower_limit = df["cgpa"].mean() - 3 * df["cgpa"].std()

print("Upper limit:", upper_limit)
print("Lower limit:", lower_limit)

# Cap outliers using np.where()
df["cgpa"] = np.where(
    df["cgpa"] > upper_limit,
    upper_limit,
    np.where(
        df["cgpa"] < lower_limit,
        lower_limit,
        df["cgpa"]
    )
)

# Check dataset shape
print("\nDataset shape after capping:")
print(df.shape)

# View updated CGPA statistics
print("\nCGPA statistics after capping:")
print(df["cgpa"].describe())
