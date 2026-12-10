
import pandas as pd

# Load required columns
df = pd.read_csv(
    "17-binning-and-binarization/train.csv"
)[["Age", "Fare", "SibSp", "Parch", "Survived"]]

# Remove missing values
df.dropna(inplace=True)

print("Dataset before creating family feature:")
print(df.head())

# Create family feature
df["family"] = df["SibSp"] + df["Parch"]

print("\nDataset after creating family feature:")
print(df.head())

# Remove original family-related columns
df.drop(columns=["SibSp", "Parch"], inplace=True)

print("\nFinal dataset:")
print(df.head())

# Separate features and target
X = df.drop(columns=["Survived"])
y = df["Survived"]

print("\nFeature columns:", X.columns.tolist())
print("Features shape:", X.shape)
print("Target shape:", y.shape)
