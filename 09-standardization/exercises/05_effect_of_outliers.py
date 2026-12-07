
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Load dataset
BASE_DIR = Path(__file__).resolve().parent.parent
df = pd.read_csv(BASE_DIR / "Social_Network_Ads.csv")

# Remove User ID and Gender
df = df.iloc[:, 2:]

# Add artificial outliers (as in the original notebook)
outliers = pd.DataFrame({
    "Age": [5, 90, 95],
    "EstimatedSalary": [1000, 250000, 350000],
    "Purchased": [0, 1, 1]
})

df = pd.concat([df, outliers], ignore_index=True)

# Visualize data with outliers
plt.figure(figsize=(7, 5))
plt.scatter(df["Age"], df["EstimatedSalary"])
plt.title("Dataset with Outliers")
plt.xlabel("Age")
plt.ylabel("Estimated Salary")
plt.show()

# Separate features and target
X = df.drop("Purchased", axis=1)
y = df["Purchased"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=0
)

# Apply StandardScaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Convert scaled data into DataFrame
X_train_scaled = pd.DataFrame(
    X_train_scaled,
    columns=X_train.columns
)

X_test_scaled = pd.DataFrame(
    X_test_scaled,
    columns=X_test.columns
)

# Compare before and after scaling
fig, (ax1, ax2) = plt.subplots(ncols=2, figsize=(12, 5))

ax1.scatter(X_train["Age"], X_train["EstimatedSalary"])
ax1.set_title("Before Scaling")

ax2.scatter(
    X_train_scaled["Age"],
    X_train_scaled["EstimatedSalary"],
    color="red"
)
ax2.set_title("After Standard Scaling")

plt.tight_layout()
plt.show()
