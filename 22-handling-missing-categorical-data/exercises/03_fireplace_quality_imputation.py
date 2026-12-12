
import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv(
    "22-handling-missing-categorical-data/train.csv",
    usecols=["FireplaceQu", "SalePrice"]
)

# Display category frequencies and mode
print("Category frequencies:")
print(df["FireplaceQu"].value_counts())

print("\nMost frequent category:")
print(df["FireplaceQu"].mode())

# Compare SalePrice distributions before imputation
fig, ax = plt.subplots()

df[df["FireplaceQu"] == "Gd"]["SalePrice"].plot(
    kind="kde", ax=ax
)

df[df["FireplaceQu"].isnull()]["SalePrice"].plot(
    kind="kde", ax=ax, color="red"
)

ax.legend(["Houses with Gd", "Houses with missing values"])
ax.set_title("FireplaceQu Before Imputation")
plt.show()

# Preserve the original Gd distribution
temp = df[df["FireplaceQu"] == "Gd"]["SalePrice"].copy()

# Impute missing values with Gd
df["FireplaceQu"] = df["FireplaceQu"].fillna("Gd")

print("\nCategory frequencies after imputation:")
print(df["FireplaceQu"].value_counts())

# Compare distributions after imputation
fig, ax = plt.subplots()

temp.plot(kind="kde", ax=ax)

df[df["FireplaceQu"] == "Gd"]["SalePrice"].plot(
    kind="kde", ax=ax, color="red"
)

ax.legend(["Original Gd distribution", "Gd after imputation"])
ax.set_title("FireplaceQu After Imputation")
plt.show()
