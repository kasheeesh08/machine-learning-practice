
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

# Load and prepare the dataset
df = pd.read_csv("25-iterative-imputer/50_Startups.csv")

df = df[
    ["R&D Spend", "Administration", "Marketing Spend", "Profit"]
]

df = (df / 10000).round(2)

np.random.seed(9)
df = df.sample(5)

df.drop(columns=["Profit"], inplace=True)

# Introduce missing values
df.iloc[1, 0] = np.nan
df.iloc[3, 1] = np.nan
df.iloc[4, 2] = np.nan

# Initial mean imputation
df0 = df.fillna(df.mean())


def perform_iteration(previous_df):
    current_df = previous_df.copy()

    # Predict missing R&D Spend
    current_df.iloc[1, 0] = np.nan

    train_data = current_df.drop(index=current_df.index[1])
    X_train = train_data.iloc[:, 1:3]
    y_train = train_data.iloc[:, 0]

    model = LinearRegression()
    model.fit(X_train, y_train)

    current_df.iloc[1, 0] = model.predict(
        current_df.iloc[[1], 1:3]
    )[0]

    # Predict missing Administration
    current_df.iloc[3, 1] = np.nan

    train_data = current_df.drop(index=current_df.index[3])
    X_train = train_data.iloc[:, [0, 2]]
    y_train = train_data.iloc[:, 1]

    model = LinearRegression()
    model.fit(X_train, y_train)

    current_df.iloc[3, 1] = model.predict(
        current_df.iloc[[3], [0, 2]]
    )[0]

    # Predict missing Marketing Spend
    current_df.iloc[4, 2] = np.nan

    train_data = current_df.drop(index=current_df.index[4])
    X_train = train_data.iloc[:, [0, 1]]
    y_train = train_data.iloc[:, 2]

    model = LinearRegression()
    model.fit(X_train, y_train)

    current_df.iloc[4, 2] = model.predict(
        current_df.iloc[[4], [0, 1]]
    )[0]

    return current_df


# Perform three iterations
df1 = perform_iteration(df0)
df2 = perform_iteration(df1)
df3 = perform_iteration(df2)

print("After first iteration:")
print(df1)

print("\nAfter second iteration:")
print(df2)

print("\nAfter third iteration:")
print(df3)

print("\nDifference between third and second iteration:")
print(df3 - df2)
