
import pandas as pd
import matplotlib.pyplot as plt

# Load the required columns
df = pd.read_csv(
    "22-handling-missing-categorical-data/train.csv",
    usecols=["GarageQual", "FireplaceQu", "SalePrice"]
)

# Display the first five rows
print("First five rows:")
print(df.head())

# Check missing values
print("\nMissing value percentages:")
print(df.isnull().mean() * 100)

# Check category frequencies
print("\nGarageQual value counts:")
print(df["GarageQual"].value_counts())

print("\nFireplaceQu value counts:")
print(df["FireplaceQu"].value_counts())

# Visualize GarageQual
df["GarageQual"].value_counts().plot(kind="bar")
plt.title("GarageQual Distribution")
plt.xlabel("Garage Quality")
plt.ylabel("Number of Houses")
plt.tight_layout()
plt.show()

# Visualize FireplaceQu
df["FireplaceQu"].value_counts().plot(kind="bar")
plt.title("FireplaceQu Distribution")
plt.xlabel("Fireplace Quality")
plt.ylabel("Number of Houses")
plt.tight_layout()
plt.show()
