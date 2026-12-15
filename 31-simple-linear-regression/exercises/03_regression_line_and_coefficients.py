
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Load the dataset
df = pd.read_csv(
    "31-simple-linear-regression/placement.csv"
)

# Separate input and output
X = df.iloc[:, 0:1]
y = df.iloc[:, -1]

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=2
)

# Train the model
lr = LinearRegression()
lr.fit(X_train, y_train)

# Visualize the regression line
plt.figure(figsize=(8, 5))

plt.scatter(
    df["cgpa"],
    df["package"],
    label="Actual observations"
)

plt.plot(
    X_train,
    lr.predict(X_train),
    color="red",
    label="Regression line"
)

plt.xlabel("CGPA")
plt.ylabel("Package (in LPA)")
plt.title("Simple Linear Regression")
plt.legend()
plt.show()

# Extract coefficient and intercept
m = lr.coef_[0]
b = lr.intercept_

print("Slope (m):", m)
print("Intercept (b):", b)

# Regression equation
print(f"\nRegression equation: y = {m:.4f}x + {b:.4f}")

# Predict package for selected CGPA values
cgpa_values = [8.58, 9.5, 100]

for value in cgpa_values:
    predicted_package = m * value + b

    print(
        f"Predicted package for CGPA {value}: "
        f"{predicted_package:.4f} LPA"
    )
