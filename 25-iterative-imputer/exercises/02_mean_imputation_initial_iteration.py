
import pandas as pd
import numpy as np

# Load and prepare the dataset
df = np.round(
    pd.read_csv("25-iterative-imputer/50_Startups.csv")[
        ["R&D Spend", "Administration", "Marketing Spend", "Profit"]
    ] / 10000
)

np.random.seed(9)
df = df.sample(5)

# Remove Profit column
df = df.iloc[:, 0:-1]

# Introduce missing values
df.iloc[1, 0] = np.nan
df.iloc[3, 1] = np.nan
df.iloc[-1, -1] = np.nan

print("Dataset with missing values:")
print(df)

# 0th iteration: Mean imputation
df0 = pd.DataFrame()

df0["R&D Spend"] = df["R&D Spend"].fillna(
    df["R&D Spend"].mean()
)

df0["Administration"] = df["Administration"].fillna(
    df["Administration"].mean()
)

df0["Marketing Spend"] = df["Marketing Spend"].fillna(
    df["Marketing Spend"].mean()
)

print("\nDataset after 0th iteration:")
print(df0)

print("\nMissing values after imputation:")
print(df0.isnull().sum())
