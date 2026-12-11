
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

# Load dataset
df = pd.read_csv("21-imputing-numerical-data/titanic_toy.csv")

# Separate features and target
X = df.drop(columns=["Survived"])
y = df["Survived"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=2
)

# Calculate mean and median
mean_age = X_train["Age"].mean()
median_age = X_train["Age"].median()

mean_fare = X_train["Fare"].mean()
median_fare = X_train["Fare"].median()

# Apply imputation
X_train["Age_median"] = X_train["Age"].fillna(median_age)
X_train["Age_mean"] = X_train["Age"].fillna(mean_age)

X_train["Fare_median"] = X_train["Fare"].fillna(median_fare)
X_train["Fare_mean"] = X_train["Fare"].fillna(mean_fare)

# Compare Age distributions
fig = plt.figure()
ax = fig.add_subplot(111)

X_train["Age"].plot(kind="kde", ax=ax)
X_train["Age_median"].plot(kind="kde", ax=ax, color="red")
X_train["Age_mean"].plot(kind="kde", ax=ax, color="green")

lines, labels = ax.get_legend_handles_labels()
ax.legend(lines, labels, loc="best")

plt.title("Age Distribution Before and After Imputation")
plt.show()

# Compare Fare distributions
fig = plt.figure()
ax = fig.add_subplot(111)

X_train["Fare"].plot(kind="kde", ax=ax)
X_train["Fare_median"].plot(kind="kde", ax=ax, color="red")
X_train["Fare_mean"].plot(kind="kde", ax=ax, color="green")

lines, labels = ax.get_legend_handles_labels()
ax.legend(lines, labels, loc="best")

plt.title("Fare Distribution Before and After Imputation")
plt.show()
