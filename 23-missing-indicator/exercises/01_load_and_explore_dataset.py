
import pandas as pd

# Load the Titanic dataset
df = pd.read_csv(
    "23-missing-indicator/train.csv",
    usecols=["Age", "Fare", "Survived"]
)

# Display first five rows
print("First five rows:")
print(df.head())

# Dataset information
print("\nDataset information:")
print(df.info())

# Missing value percentages
print("\nMissing value percentages:")
print(df.isnull().mean() * 100)

# Missing value counts
print("\nMissing value counts:")
print(df.isnull().sum())

# Basic statistical summary
print("\nStatistical summary:")
print(df.describe())
