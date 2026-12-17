
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Load dataset
df = pd.read_csv(
    "32-regression-metrics/placement.csv"
)

# Explore dataset
print("First five records:")
print(df.head())

print("\nDataset shape:", df.shape)

# Visualize CGPA against package
plt.scatter(df["cgpa"], df["package"])
plt.xlabel("CGPA")
plt.ylabel("Package (in LPA)")
plt.title("CGPA vs Package")
plt.show()

# Separate features and target
X = df.iloc[:, 0:1]
y = df.iloc[:, -1]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=2
)

# Train model
lr = LinearRegression()
lr.fit(X_train, y_train)

# Plot regression line
plt.scatter(df["cgpa"], df["package"])
plt.plot(X_train, lr.predict(X_train), color="red")
plt.xlabel("CGPA")
plt.ylabel("Package (in LPA)")
plt.title("Linear Regression")
plt.show()

# Predict test data
y_pred = lr.predict(X_test)

print("\nActual values:")
print(y_test.values)

print("\nPredicted values:")
print(y_pred)
