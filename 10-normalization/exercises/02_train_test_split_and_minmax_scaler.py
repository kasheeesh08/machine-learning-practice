
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

# Load dataset
BASE_DIR = Path(__file__).resolve().parent.parent

df = pd.read_csv(
    BASE_DIR / "wine_data.csv",
    header=None,
    usecols=[0, 1, 2]
)

df.columns = ["Class label", "Alcohol", "Malic acid"]

# Separate features and target
X = df.drop("Class label", axis=1)
y = df["Class label"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=0
)

print("Training data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)

# Initialize MinMaxScaler
scaler = MinMaxScaler()

# Fit scaler on training data
scaler.fit(X_train)

# Transform training and testing data
X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Convert arrays into DataFrames
X_train_scaled = pd.DataFrame(
    X_train_scaled,
    columns=X_train.columns
)

X_test_scaled = pd.DataFrame(
    X_test_scaled,
    columns=X_test.columns
)

# Display scaler parameters
print("\nMinimum values:", scaler.data_min_)
print("Maximum values:", scaler.data_max_)

# Compare original and normalized data
print("\nOriginal Training Data:")
print(np.round(X_train.describe(), 2))

print("\nNormalized Training Data:")
print(np.round(X_train_scaled.describe(), 2))
