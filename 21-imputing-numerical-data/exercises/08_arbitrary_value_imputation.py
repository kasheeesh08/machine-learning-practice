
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

# Apply arbitrary value imputation
X_train["Age_99"] = X_train["Age"].fillna(99)
X_train["Age_minus1"] = X_train["Age"].fillna(-1)

X_train["Fare_999"] = X_train["Fare"].fillna(999)
X_train["Fare_minus1"] = X_train["Fare"].fillna(-1)

# Display sample data
print("Imputed data:")
print(X_train.sample(5, random_state=2))

# Compare variances
print("\nAge variance:")
print("Original:", X_train["Age"].var())
print("After 99 imputation:", X_train["Age_99"].var())
print("After -1 imputation:", X_train["Age_minus1"].var())

print("\nFare variance:")
print("Original:", X_train["Fare"].var())
print("After 999 imputation:", X_train["Fare_999"].var())
print("After -1 imputation:", X_train["Fare_minus1"].var())

# Compare Age distributions
fig = plt.figure()
ax = fig.add_subplot(111)

X_train["Age"].plot(kind="kde", ax=ax)
X_train["Age_99"].plot(kind="kde", ax=ax, color="red")
X_train["Age_minus1"].plot(kind="kde", ax=ax, color="green")

lines, labels = ax.get_legend_handles_labels()
ax.legend(lines, labels, loc="best")
plt.title("Age: Original vs Arbitrary Imputation")
plt.show()

# Compare Fare distributions
fig = plt.figure()
ax = fig.add_subplot(111)

X_train["Fare"].plot(kind="kde", ax=ax)
X_train["Fare_999"].plot(kind="kde", ax=ax, color="red")
X_train["Fare_minus1"].plot(kind="kde", ax=ax, color="green")

lines, labels = ax.get_legend_handles_labels()
ax.legend(lines, labels, loc="best")
plt.title("Fare: Original vs Arbitrary Imputation")
plt.show()

# Covariance and correlation
print("\nCovariance matrix:")
print(X_train.cov(numeric_only=True))

print("\nCorrelation matrix:")
print(X_train.corr(numeric_only=True))
