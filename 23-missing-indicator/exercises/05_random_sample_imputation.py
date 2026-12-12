
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split

# Load dataset
df = pd.read_csv(
    "23-missing-indicator/train.csv",
    usecols=["Age", "Fare", "Survived"]
)

# Separate features and target
X = df.drop(columns=["Survived"])
y = df["Survived"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=2
)

# Create copies for imputation
X_train = X_train.copy()
X_test = X_test.copy()

X_train["Age_imputed"] = X_train["Age"]
X_test["Age_imputed"] = X_test["Age"]

# Randomly sample observed Age values from training data
train_missing = X_train["Age_imputed"].isnull()
test_missing = X_test["Age_imputed"].isnull()

X_train.loc[train_missing, "Age_imputed"] = (
    X_train["Age"].dropna()
    .sample(train_missing.sum(), random_state=42)
    .values
)

X_test.loc[test_missing, "Age_imputed"] = (
    X_train["Age"].dropna()
    .sample(test_missing.sum(), random_state=42)
    .values
)

# Compare distributions
sns.kdeplot(data=X_train, x="Age", label="Original")
sns.kdeplot(data=X_train, x="Age_imputed", label="Imputed")
plt.title("Age Distribution Before and After Imputation")
plt.legend()
plt.show()

# Compare variance
print("Original variance:", X_train["Age"].var())
print("Variance after imputation:", X_train["Age_imputed"].var())

# Compare covariance
print("\nCovariance:")
print(X_train[["Fare", "Age", "Age_imputed"]].cov())

# Compare boxplots
X_train[["Age", "Age_imputed"]].boxplot()
plt.title("Age Before and After Random Imputation")
plt.show()
