
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Load dataset
df = pd.read_csv(
    "32-regression-metrics/placement.csv"
)

# Create an additional feature related to package
np.random.seed(42)

new_df = df.copy()

new_df["iq"] = (
    new_df["package"] +
    (np.random.randint(-12, 12, 200) / 10)
)

new_df = new_df[
    ["cgpa", "iq", "package"]
]

print("Dataset with additional feature:")
print(new_df.head())

# Visualize IQ against package
import matplotlib.pyplot as plt

plt.scatter(new_df["iq"], new_df["package"])
plt.xlabel("IQ")
plt.ylabel("Package (in LPA)")
plt.title("IQ vs Package")
plt.show()

# Separate features and target
X = new_df.iloc[:, 0:2]
y = new_df.iloc[:, -1]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=2
)

# Train model
lr = LinearRegression()
lr.fit(X_train, y_train)

# Predict
y_pred = lr.predict(X_test)

# Calculate R2
r2 = r2_score(y_test, y_pred)

# Calculate adjusted R2
n = X_test.shape[0]
k = X_test.shape[1]

adjusted_r2 = 1 - (
    (1 - r2) * (n - 1) / (n - k - 1)
)

print("\nR2 Score:", r2)
print("Adjusted R2 Score:", adjusted_r2)
