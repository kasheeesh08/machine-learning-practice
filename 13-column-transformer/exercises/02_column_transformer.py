
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from sklearn.compose import ColumnTransformer

# Load dataset
BASE_DIR = Path(__file__).resolve().parent.parent
df = pd.read_csv(BASE_DIR / "covid_toy.csv")

print("Original Dataset:")
print(df.head())

# Separate input features and target
X = df.drop(columns=["has_covid"])
y = df["has_covid"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Define all transformations in one ColumnTransformer
transformer = ColumnTransformer(
    transformers=[
        (
            "imputer",
            SimpleImputer(),
            ["fever"]
        ),
        (
            "ordinal",
            OrdinalEncoder(categories=[["Mild", "Strong"]]),
            ["cough"]
        ),
        (
            "onehot",
            OneHotEncoder(
                drop="first",
                sparse_output=False,
                handle_unknown="ignore"
            ),
            ["gender", "city"]
        )
    ],
    remainder="passthrough"
)

# Fit on training data and transform
X_train_transformed = transformer.fit_transform(X_train)

# Transform test data using the fitted transformer
X_test_transformed = transformer.transform(X_test)

# Display results
print("\nOriginal Training Shape:", X_train.shape)
print("Transformed Training Shape:", X_train_transformed.shape)

print("\nOriginal Testing Shape:", X_test.shape)
print("Transformed Testing Shape:", X_test_transformed.shape)

print("\nTransformed Training Data:")
print(X_train_transformed[:5])

print("\nTransformation Details:")
print(transformer)
