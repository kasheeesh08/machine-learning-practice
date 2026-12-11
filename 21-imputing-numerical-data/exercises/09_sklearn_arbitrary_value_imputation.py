
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer

# Load dataset
df = pd.read_csv("21-imputing-numerical-data/titanic_toy.csv")

# Separate features and target
X = df.drop(columns=["Survived"])
y = df["Survived"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=2
)

# Create arbitrary value imputers
imputer1 = SimpleImputer(
    strategy="constant",
    fill_value=99
)

imputer2 = SimpleImputer(
    strategy="constant",
    fill_value=999
)

# Apply imputers using ColumnTransformer
trf = ColumnTransformer([
    ("imputer1", imputer1, ["Age"]),
    ("imputer2", imputer2, ["Fare"])
], remainder="passthrough")

# Fit transformer on training data
trf.fit(X_train)

# Display learned imputation values
print("Age imputation value:")
print(trf.named_transformers_["imputer1"].statistics_)

print("\nFare imputation value:")
print(trf.named_transformers_["imputer2"].statistics_)

# Transform training and testing data
X_train = trf.transform(X_train)
X_test = trf.transform(X_test)

print("\nTransformed training data:")
print(X_train)

print("\nTransformed testing data:")
print(X_test)

print("\nTraining shape:", X_train.shape)
print("Testing shape:", X_test.shape)
