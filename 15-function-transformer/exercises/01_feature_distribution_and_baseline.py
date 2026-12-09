
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as stats

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

# Locate project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load required columns
df = pd.read_csv(
    BASE_DIR / "train.csv",
    usecols=["Age", "Fare", "Survived"]
)

print("First five rows:")
print(df.head())

print("\nMissing values:")
print(df.isnull().sum())

# Fill missing Age values with the mean
df["Age"] = df["Age"].fillna(df["Age"].mean())

print("\nDataset after handling missing values:")
print(df.head())

# Separate features and target
X = df[["Age", "Fare"]]
y = df["Survived"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Plot PDF and Q-Q plot for Age
plt.figure(figsize=(14, 4))

plt.subplot(121)
sns.histplot(X_train["Age"], kde=True)
plt.title("Age PDF")

plt.subplot(122)
stats.probplot(X_train["Age"], dist="norm", plot=plt)
plt.title("Age Q-Q Plot")

plt.tight_layout()
plt.show()

# Plot PDF and Q-Q plot for Fare
plt.figure(figsize=(14, 4))

plt.subplot(121)
sns.histplot(X_train["Fare"], kde=True)
plt.title("Fare PDF")

plt.subplot(122)
stats.probplot(X_train["Fare"], dist="norm", plot=plt)
plt.title("Fare Q-Q Plot")

plt.tight_layout()
plt.show()

# Train baseline models
clf = LogisticRegression(max_iter=1000)
clf2 = DecisionTreeClassifier(random_state=42)

clf.fit(X_train, y_train)
clf2.fit(X_train, y_train)

# Predictions
y_pred = clf.predict(X_test)
y_pred1 = clf2.predict(X_test)

# Display accuracy
print("\nBaseline Model Accuracy:")
print("Logistic Regression:", accuracy_score(y_test, y_pred))
print("Decision Tree:", accuracy_score(y_test, y_pred1))
