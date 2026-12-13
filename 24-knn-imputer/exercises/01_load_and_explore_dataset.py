
import pandas as pd

# Load the dataset and select required columns
df = pd.read_csv(
    "24-knn-imputer/train.csv"
)[["Age", "Pclass", "Fare", "Survived"]]

# Display first five rows
print("First five rows:")
print(df.head())

# Dataset information
print("\nDataset information:")
df.info()

# Missing value counts
print("\nMissing value counts:")
print(df.isnull().sum())

# Missing value percentages
print("\nMissing value percentages:")
print(df.isnull().mean() * 100)

# Statistical summary
print("\nStatistical summary:")
print(df.describe())
