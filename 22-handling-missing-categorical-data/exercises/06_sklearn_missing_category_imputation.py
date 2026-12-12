
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer

# Load dataset
df = pd.read_csv(
    "22-handling-missing-categorical-data/train.csv",
    usecols=["GarageQual", "FireplaceQu", "SalePrice"]
)

# Separate features and target
X = df.drop(columns=["SalePrice"])
y = df["SalePrice"]

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create the imputer
imputer = SimpleImputer(
    strategy="constant",
    fill_value="Missing"
)

# Fit on training data and transform both sets
X_train = imputer.fit_transform(X_train)
X_test = imputer.transform(X_test)

# Display learned imputation statistics
print("Imputer statistics:")
print(imputer.statistics_)

print("\nTraining data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)
