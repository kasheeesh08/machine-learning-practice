
import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv(
    "22-handling-missing-categorical-data/train.csv",
    usecols=["GarageQual", "FireplaceQu", "SalePrice"]
)

# Find the most frequent categories
print("GarageQual mode:")
print(df["GarageQual"].mode())

print("\nFireplaceQu mode:")
print(df["FireplaceQu"].mode())

# Compare SalePrice distributions before imputation
fig, ax = plt.subplots()

df[df["GarageQual"] == "TA"]["SalePrice"].plot(
    kind="kde", ax=ax, label="Houses with TA"
)
df[df["GarageQual"].isnull()]["SalePrice"].plot(
    kind="kde", ax=ax, label="Houses with missing GarageQual"
)

ax.set_title("GarageQual: Before Imputation")
ax.legend()
plt.show()

# Store original SalePrice distribution for comparison
original_garage = df.loc[df["GarageQual"] == "TA", "SalePrice"].copy()

# Impute missing GarageQual values with TA
df["GarageQual"] = df["GarageQual"].fillna("TA")

# Compare distributions after imputation
fig, ax = plt.subplots()

original_garage.plot(kind="kde", ax=ax, label="Original TA distribution")
df.loc[df["GarageQual"] == "TA", "SalePrice"].plot(
    kind="kde", ax=ax, label="TA after imputation"
)

ax.set_title("GarageQual: After Imputation")
ax.legend()
plt.show()
