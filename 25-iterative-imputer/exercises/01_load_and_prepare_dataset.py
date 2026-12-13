
import pandas as pd
import numpy as np

from sklearn.linear_model import LinearRegression

# Load selected columns and scale values
df = np.round(
    pd.read_csv("25-iterative-imputer/50_Startups.csv")[
        ["R&D Spend", "Administration", "Marketing Spend", "Profit"]
    ] / 10000
)

# Select five random rows
np.random.seed(9)
df = df.sample(5)

print("Sampled dataset:")
print(df)

# Remove the Profit column
df = df.iloc[:, 0:-1]

print("\nDataset after removing Profit:")
print(df)

# Introduce missing values as in the original notebook
df.iloc[1, 0] = np.nan
df.iloc[3, 1] = np.nan
df.iloc[-1, -1] = np.nan

print("\nDataset with missing values:")
print(df)

print("\nMissing value counts:")
print(df.isnull().sum())
