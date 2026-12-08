
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

# Load dataset
BASE_DIR = Path(__file__).resolve().parent.parent
df = pd.read_csv(BASE_DIR / "cars.csv")

# Separate input features and target
X = df.iloc[:, 0:4]
y = df.iloc[:, -1]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=2
)

print("Training data:")
print(X_train.head())

# Create OneHotEncoder
# drop='first' removes the first category
ohe = OneHotEncoder(
    drop="first",
    sparse_output=False,
    dtype=np.int32,
    handle_unknown="ignore"
)

# Fit and transform training categorical columns
X_train_new = ohe.fit_transform(
    X_train[["fuel", "owner"]]
)

# Transform testing categorical columns using the same encoder
X_test_new = ohe.transform(
    X_test[["fuel", "owner"]]
)

print("\nEncoded training data shape:", X_train_new.shape)
print("Encoded testing data shape:", X_test_new.shape)

print("\nCategories learned:")
print(ohe.categories_)

# Combine encoded columns with numerical columns
X_train_final = np.hstack(
    (X_train[["brand", "km_driven"]].values, X_train_new)
)

print("\nFinal training feature array:")
print(X_train_final[:5])

print("\nFinal training feature shape:", X_train_final.shape)
