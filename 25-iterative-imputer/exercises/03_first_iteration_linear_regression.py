
import pandas as pd
import numpy as np

from sklearn.linear_model import LinearRegression

# Load and prepare the dataset
df = np.round(
    pd.read_csv("25-iterative-imputer/50_Startups.csv")[
        ["R&D Spend", "Administration", "Marketing Spend", "Profit"]
    ] / 10000
)

np.random.seed(9)
df = df.sample(5)
df = df.iloc[:, 0:-1]

# Introduce missing values
df.iloc[1, 0] = np.nan
df.iloc[3, 1] = np.nan
df.iloc[-1, -1] = np.nan

# 0th iteration: Mean imputation
df0 = pd.DataFrame()

for col in df.columns:
    df0[col] = df[col].fillna(df[col].mean())

print("0th iteration:")
print(df0)

# First iteration
df1 = df0.copy()
lr = LinearRegression()

# 1. Predict missing R&D Spend
df1.iloc[1, 0] = np.nan

X = df1.iloc[[0, 2, 3, 4], 1:3]
y = df1.iloc[[0, 2, 3, 4], 0]

lr.fit(X, y)

prediction = lr.predict(
    df1.iloc[1, 1:].values.reshape(1, 2)
)[0]

df1.iloc[1, 0] = prediction

print("\nPredicted R&D Spend:", prediction)

# 2. Predict missing Administration
df1.iloc[3, 1] = np.nan

X = df1.iloc[[0, 1, 2, 4], [0, 2]]
y = df1.iloc[[0, 1, 2, 4], 1]

lr.fit(X, y)

prediction = lr.predict(
    df1.iloc[3, [0, 2]].values.reshape(1, 2)
)[0]

df1.iloc[3, 1] = prediction

print("Predicted Administration:", prediction)

# 3. Predict missing Marketing Spend
df1.iloc[4, -1] = np.nan

X = df1.iloc[0:4, 0:2]
y = df1.iloc[0:4, -1]

lr.fit(X, y)

prediction = lr.predict(
    df1.iloc[4, 0:2].values.reshape(1, 2)
)[0]

df1.iloc[4, -1] = prediction

print("Predicted Marketing Spend:", prediction)

# Display first iteration
print("\nDataset after first iteration:")
print(df1)

# Compare 0th and 1st iterations
print("\nDifference between iterations:")
print(df1 - df0)
