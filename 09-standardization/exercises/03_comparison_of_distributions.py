
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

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
    X, y, test_size=0.3, random_state=0
)

# Standardize features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

X_train_scaled = pd.DataFrame(
    X_train_scaled,
    columns=X_train.columns
)

# Compare Age distributions
fig, (ax1, ax2) = plt.subplots(ncols=2, figsize=(12, 5))

ax1.set_title("Age Distribution Before Scaling")
sns.kdeplot(X_train["Age"], ax=ax1)

ax2.set_title("Age Distribution After Standard Scaling")
sns.kdeplot(X_train_scaled["Age"], ax=ax2)

plt.tight_layout()
plt.show()

# Compare Salary distributions
fig, (ax1, ax2) = plt.subplots(ncols=2, figsize=(12, 5))

ax1.set_title("Salary Distribution Before Scaling")
sns.kdeplot(X_train["EstimatedSalary"], ax=ax1)

ax2.set_title("Salary Distribution After Standard Scaling")
sns.kdeplot(X_train_scaled["EstimatedSalary"], ax=ax2)

plt.tight_layout()
plt.show()
