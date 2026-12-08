
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder

# Load dataset
BASE_DIR = Path(__file__).resolve().parent.parent
df = pd.read_csv(BASE_DIR / "customer.csv")

# Keep only required columns
df = df.iloc[:, 2:]

# Separate input features and target
X = df.drop("purchased", axis=1)
y = df["purchased"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Original training data:")
print(X_train.head())

# Define the ordinal category order
oe = OrdinalEncoder(
    categories=[
        ["Poor", "Average", "Good"],
        ["School", "UG", "PG"]
    ]
)

# Fit encoder on training data
oe.fit(X_train)

# Transform training and testing data
X_train_encoded = oe.transform(X_train)
X_test_encoded = oe.transform(X_test)

# Convert encoded arrays back to DataFrames
X_train_encoded = pd.DataFrame(
    X_train_encoded,
    columns=X_train.columns,
    index=X_train.index
)

X_test_encoded = pd.DataFrame(
    X_test_encoded,
    columns=X_test.columns,
    index=X_test.index
)

print("\nEncoded training data:")
print(X_train_encoded.head())

print("\nEncoded testing data:")
print(X_test_encoded.head())

print("\nCategories learned by the encoder:")
print(oe.categories_)
