
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer, MissingIndicator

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

# Create and fit the missing indicator
indicator = MissingIndicator()
indicator.fit(X_train)

# Identify features containing missing values
print("Features with missing values:")
print(indicator.features_)

# Generate missing indicators
X_train_missing = indicator.transform(X_train)
X_test_missing = indicator.transform(X_test)

print("\nTraining missing indicators:")
print(X_train_missing[:5])

# Add indicator columns to original datasets
indicator_columns = [
    f"{X_train.columns[i]}_NA" for i in indicator.features_
]

X_train[indicator_columns] = X_train_missing
X_test[indicator_columns] = X_test_missing

print("\nTraining data with indicators:")
print(X_train.head())

print("\nTesting data with indicators:")
print(X_test.head())

# Impute original missing values
imputer = SimpleImputer()

X_train_imputed = imputer.fit_transform(X_train)
X_test_imputed = imputer.transform(X_test)

print("\nTraining shape after imputation:", X_train_imputed.shape)
print("Testing shape after imputation:", X_test_imputed.shape)
