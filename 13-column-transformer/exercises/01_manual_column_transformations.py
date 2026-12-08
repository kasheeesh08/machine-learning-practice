
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

# Load dataset
BASE_DIR = Path(__file__).resolve().parent.parent
df = pd.read_csv(BASE_DIR / "covid_toy.csv")

print("Original Dataset:")
print(df.head())

print("\nMissing Values:")
print(df.isnull().sum())

# Separate features and target
X = df.drop(columns=["has_covid"])
y = df["has_covid"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2
)

# 1. Impute missing fever values
si = SimpleImputer()

X_train_fever = si.fit_transform(X_train[["fever"]])
X_test_fever = si.transform(X_test[["fever"]])

# 2. Ordinal encode cough
oe = OrdinalEncoder(categories=[["Mild", "Strong"]])

X_train_cough = oe.fit_transform(X_train[["cough"]])
X_test_cough = oe.transform(X_test[["cough"]])

# 3. One-Hot Encode gender and city
ohe = OneHotEncoder(drop="first", sparse_output=False)

X_train_gender_city = ohe.fit_transform(
    X_train[["gender", "city"]]
)

X_test_gender_city = ohe.transform(
    X_test[["gender", "city"]]
)

# 4. Extract age without transformation
X_train_age = X_train[["age"]].values
X_test_age = X_test[["age"]].values

# Combine all transformed columns
X_train_transformed = np.concatenate(
    (
        X_train_age,
        X_train_fever,
        X_train_gender_city,
        X_train_cough
    ),
    axis=1
)

X_test_transformed = np.concatenate(
    (
        X_test_age,
        X_test_fever,
        X_test_gender_city,
        X_test_cough
    ),
    axis=1
)

# Display results
print("\nOriginal Training Shape:", X_train.shape)
print("Transformed Training Shape:", X_train_transformed.shape)

print("\nOriginal Testing Shape:", X_test.shape)
print("Transformed Testing Shape:", X_test_transformed.shape)

print("\nTransformed Training Data:")
print(X_train_transformed[:5])

