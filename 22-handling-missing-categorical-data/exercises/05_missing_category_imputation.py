
import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv(
    "22-handling-missing-categorical-data/train.csv",
    usecols=["GarageQual", "FireplaceQu", "SalePrice"]
)

# Check missing value percentages
print("Missing value percentages:")
print(df.isnull().mean() * 100)

# Plot GarageQual distribution before imputation
df["GarageQual"].value_counts().sort_values(
    ascending=False
).plot.bar()

plt.xlabel("GarageQual")
plt.ylabel("Number of houses")
plt.title("GarageQual Before Imputation")
plt.show()

# Replace missing values with a separate category
df["GarageQual"] = df["GarageQual"].fillna("Missing")

# Plot distribution after imputation
df["GarageQual"].value_counts().sort_values(
    ascending=False
).plot.bar()

plt.xlabel("GarageQual")
plt.ylabel("Number of houses")
plt.title("GarageQual After Missing Category Imputation")
plt.show()

print("\nCategory frequencies after imputation:")
print(df["GarageQual"].value_counts())
