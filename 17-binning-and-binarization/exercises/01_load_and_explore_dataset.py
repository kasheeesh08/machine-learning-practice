
import pandas as pd

# Load only the required columns
df = pd.read_csv(
    "17-binning-and-binarization/train.csv",
    usecols=["Age", "Fare", "Survived"]
)

# Remove rows containing missing values
df.dropna(inplace=True)

# Explore the dataset
print("Dataset shape:")
print(df.shape)

print("\nFirst five rows:")
print(df.head())

# Separate features and target
X = df.iloc[:, 1:]
y = df.iloc[:, 0]

print("\nFeature columns:")
print(X.columns.tolist())

print("\nFeatures shape:", X.shape)
print("Target shape:", y.shape)
