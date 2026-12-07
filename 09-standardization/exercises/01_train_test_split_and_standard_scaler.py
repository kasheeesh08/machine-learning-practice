
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Load dataset
BASE_DIR = Path(__file__).resolve().parent.parent
df = pd.read_csv(BASE_DIR / "Social_Network_Ads.csv")

# Remove User ID and Gender
df = df.iloc[:, 2:]

# Separate features and target
X = df.drop("Purchased", axis=1)
y = df["Purchased"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=0
)

print("Training data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)

# Apply StandardScaler
scaler = StandardScaler()

# Fit only on training data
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

print("\nScaler Mean:", scaler.mean_)

print("\nBefore Scaling:")
print(X_train.describe().round(2))

print("\nAfter Scaling:")
print(X_train_scaled.describe().round(2))
