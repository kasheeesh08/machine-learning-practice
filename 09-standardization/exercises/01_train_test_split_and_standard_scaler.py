
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Load dataset
BASE_DIR = Path(__file__).resolve().parent.parent
df = pd.read_csv(BASE_DIR / "Social_Network_Ads.csv")

# Remove User ID and Gender columns
df = df.iloc[:, 2:]

# Display random sample
print("Random Sample:")
print(df.sample(5))

# Separate features and target, then split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    df.drop("Purchased", axis=1),
    df["Purchased"],
    test_size=0.3,
    random_state=0
)

print("\nTraining data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)

# Initialize StandardScaler
scaler = StandardScaler()

# Fit scaler on training data
scaler.fit(X_train)

# Transform training and testing data
X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Display scaler parameters
print("\nScaler Mean:")
print(scaler.mean_)

# Convert scaled arrays into DataFrames
X_train_scaled = pd.DataFrame(
    X_train_scaled,
    columns=X_train.columns
)

X_test_scaled = pd.DataFrame(
    X_test_scaled,
    columns=X_test.columns
)

# Compare original and scaled data
print("\nOriginal Training Data:")
print(np.round(X_train.describe(), 1))

print("\nScaled Training Data:")
print(np.round(X_train_scaled.describe(), 1))
