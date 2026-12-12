
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split

# Load the house dataset
df = pd.read_csv(
    "23-missing-indicator/house-train.csv",
    usecols=["GarageQual", "FireplaceQu", "SalePrice"]
)

# Inspect missing values
print("Missing value percentages:")
print(df.isnull().mean() * 100)

# Separate features and target
X = df[["GarageQual", "FireplaceQu", "SalePrice"]]
y = df["SalePrice"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=2
)

X_train = X_train.copy()
X_test = X_test.copy()

# Create columns for imputed values
for col in ["GarageQual", "FireplaceQu"]:
    X_train[f"{col}_imputed"] = X_train[col]
    X_test[f"{col}_imputed"] = X_test[col]

# Randomly sample observed categories from training data
for col in ["GarageQual", "FireplaceQu"]:
    train_missing = X_train[f"{col}_imputed"].isnull()
    test_missing = X_test[f"{col}_imputed"].isnull()

    X_train.loc[train_missing, f"{col}_imputed"] = (
        X_train[col].dropna()
        .sample(train_missing.sum(), random_state=42)
        .values
    )

    X_test.loc[test_missing, f"{col}_imputed"] = (
        X_train[col].dropna()
        .sample(test_missing.sum(), random_state=42)
        .values
    )

# Compare category proportions
for col in ["GarageQual", "FireplaceQu"]:
    comparison = pd.concat(
        [
            X_train[col].value_counts(normalize=True),
            X_train[f"{col}_imputed"].value_counts(normalize=True)
        ],
        axis=1
    )

    comparison.columns = ["Original", "Imputed"]

    print(f"\n{col} category proportions:")
    print(comparison)

# Compare SalePrice distributions by FireplaceQu category
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for category in X_train["FireplaceQu"].dropna().unique():
    sns.kdeplot(
        data=X_train[X_train["FireplaceQu"] == category],
        x="SalePrice",
        ax=axes[0],
        label=str(category)
    )

for category in X_train["FireplaceQu_imputed"].dropna().unique():
    sns.kdeplot(
        data=X_train[X_train["FireplaceQu_imputed"] == category],
        x="SalePrice",
        ax=axes[1],
        label=str(category)
    )

axes[0].set_title("Original FireplaceQu")
axes[1].set_title("FireplaceQu After Imputation")

axes[0].legend()
axes[1].legend()

plt.tight_layout()
plt.show()
