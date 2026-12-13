
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.impute import KNNImputer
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

# Apply KNN Imputation
knn = KNNImputer(
    n_neighbors=3,
    weights="distance"
)

X_train_transformed = knn.fit_transform(X_train)
X_test_transformed = knn.transform(X_test)

# Train Logistic Regression
lr = LogisticRegression()

lr.fit(X_train_transformed, y_train)

# Make predictions
y_pred = lr.predict(X_test_transformed)

# Evaluate model
accuracy = accuracy_score(y_test, y_pred)

print("KNN Imputer parameters:")
print("Neighbors:", knn.n_neighbors)
print("Weights:", knn.weights)

print("\nModel accuracy:", accuracy)
