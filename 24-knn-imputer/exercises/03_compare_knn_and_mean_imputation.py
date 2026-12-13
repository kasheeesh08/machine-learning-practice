
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_csv(
    "24-knn-imputer/train.csv"
)[["Age", "Pclass", "Fare", "Survived"]]

# Separate features and target
X = df.drop(columns=["Survived"])
y = df["Survived"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=2
)

# -------------------------------
# 1. KNN Imputation
# -------------------------------
knn = KNNImputer(
    n_neighbors=3,
    weights="distance"
)

X_train_knn = knn.fit_transform(X_train)
X_test_knn = knn.transform(X_test)

lr_knn = LogisticRegression()
lr_knn.fit(X_train_knn, y_train)

y_pred_knn = lr_knn.predict(X_test_knn)

knn_accuracy = accuracy_score(y_test, y_pred_knn)

# -------------------------------
# 2. Mean Imputation
# -------------------------------
si = SimpleImputer()

X_train_mean = si.fit_transform(X_train)
X_test_mean = si.transform(X_test)

lr_mean = LogisticRegression()
lr_mean.fit(X_train_mean, y_train)

y_pred_mean = lr_mean.predict(X_test_mean)

mean_accuracy = accuracy_score(y_test, y_pred_mean)

# -------------------------------
# Compare results
# -------------------------------
print("KNN Imputation Accuracy:", knn_accuracy)
print("Mean Imputation Accuracy:", mean_accuracy)

print("\nComparison:")
if knn_accuracy > mean_accuracy:
    print("KNN Imputation performed better.")
elif mean_accuracy > knn_accuracy:
    print("Mean Imputation performed better.")
else:
    print("Both methods achieved the same accuracy.")
