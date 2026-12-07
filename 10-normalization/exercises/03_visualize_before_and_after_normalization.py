
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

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

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    df.drop("Class label", axis=1),
    df["Class label"],
    test_size=0.3,
    random_state=0
)

# Apply MinMaxScaler
scaler = MinMaxScaler()
scaler.fit(X_train)

X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Convert scaled arrays into DataFrames
X_train_scaled = pd.DataFrame(
    X_train_scaled,
    columns=X_train.columns
)

X_test_scaled = pd.DataFrame(
    X_test_scaled,
    columns=X_test.columns
)

# Compare descriptive statistics
print("Before Normalization:")
print(np.round(X_train.describe(), 1))

print("\nAfter Normalization:")
print(np.round(X_train_scaled.describe(), 1))

# Scatter plots: Before and After Normalization
fig, (ax1, ax2) = plt.subplots(ncols=2, figsize=(12, 5))

ax1.scatter(
    X_train["Alcohol"],
    X_train["Malic acid"],
    c=y_train
)
ax1.set_title("Before Normalization")
ax1.set_xlabel("Alcohol")
ax1.set_ylabel("Malic acid")

ax2.scatter(
    X_train_scaled["Alcohol"],
    X_train_scaled["Malic acid"],
    c=y_train
)
ax2.set_title("After Normalization")
ax2.set_xlabel("Alcohol")
ax2.set_ylabel("Malic acid")

plt.tight_layout()
plt.show()

# KDE plots: Both features together
fig, (ax1, ax2) = plt.subplots(ncols=2, figsize=(12, 5))

ax1.set_title("Before Normalization")
sns.kdeplot(X_train["Alcohol"], ax=ax1, label="Alcohol")
sns.kdeplot(X_train["Malic acid"], ax=ax1, label="Malic acid")
ax1.legend()

ax2.set_title("After Normalization")
sns.kdeplot(X_train_scaled["Alcohol"], ax=ax2, label="Alcohol")
sns.kdeplot(X_train_scaled["Malic acid"], ax=ax2, label="Malic acid")
ax2.legend()

plt.tight_layout()
plt.show()

# Individual Alcohol distribution comparison
fig, (ax1, ax2) = plt.subplots(ncols=2, figsize=(12, 5))

ax1.set_title("Alcohol Before Normalization")
sns.kdeplot(X_train["Alcohol"], ax=ax1)

ax2.set_title("Alcohol After Normalization")
sns.kdeplot(X_train_scaled["Alcohol"], ax=ax2)

plt.tight_layout()
plt.show()

# Individual Malic acid distribution comparison
fig, (ax1, ax2) = plt.subplots(ncols=2, figsize=(12, 5))

ax1.set_title("Malic Acid Before Normalization")
sns.kdeplot(X_train["Malic acid"], ax=ax1)

ax2.set_title("Malic Acid After Normalization")
sns.kdeplot(X_train_scaled["Malic acid"], ax=ax2)

plt.tight_layout()
plt.show()
