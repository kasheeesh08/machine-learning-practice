
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Load the dataset
df = pd.read_csv(
    "31-simple-linear-regression/placement.csv"
)

# Separate input and output
X = df.iloc[:, 0:1]
y = df.iloc[:, -1]

print("Input features:")
print(X.head())

print("\nTarget variable:")
print(y.head())

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=2
)

print("\nTraining data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)

# Create Linear Regression model
lr = LinearRegression()

# Train the model
lr.fit(X_train, y_train)

print("\nModel training completed.")

# Predict the first test observation
prediction = lr.predict(X_test.iloc[[0]])

print("\nActual package:", y_test.iloc[0])
print("Predicted package:", prediction[0])
