
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Load dataset
BASE_DIR = Path(__file__).resolve().parent.parent
df = pd.read_csv(BASE_DIR / "customer.csv")

# Keep required columns
df = df.iloc[:, 2:]

# Separate input features and target
X = df.drop("purchased", axis=1)
y = df["purchased"]

# Split dataset (same split as Exercise 2)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Original target values:")
print(y_train.head())

# Create LabelEncoder
le = LabelEncoder()

# Fit encoder on training target
le.fit(y_train)

# Display classes learned by encoder
print("\nClasses learned by LabelEncoder:")
print(le.classes_)

# Transform training and testing target values
y_train_encoded = le.transform(y_train)
y_test_encoded = le.transform(y_test)

print("\nEncoded training target:")
print(y_train_encoded[:10])

print("\nEncoded testing target:")
print(y_test_encoded[:10])

# Display mapping
print("\nLabel mapping:")
for label, encoded_value in zip(le.classes_, le.transform(le.classes_)):
    print(f"{label} -> {encoded_value}")
