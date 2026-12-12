
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_csv(
    "23-missing-indicator/train.csv",
    usecols=["Age", "Fare", "Survived"]
)

# Separate features and target
X = df.drop(columns=["Survived"])
y = df["Survived"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=2
)

# Impute missing values and automatically add indicators
imputer = SimpleImputer(add_indicator=True)

X_train_transformed = imputer.fit_transform(X_train)
X_test_transformed = imputer.transform(X_test)

print("Original feature columns:", X.columns.tolist())
print("Indicator features:", imputer.indicator_.features_)

print("\nTraining shape:", X_train_transformed.shape)
print("Testing shape:", X_test_transformed.shape)

# Train Logistic Regression
model = LogisticRegression()
model.fit(X_train_transformed, y_train)

# Predict and evaluate
y_pred = model.predict(X_test_transformed)

print("\nAccuracy with automatic missing indicators:")
print(accuracy_score(y_test, y_pred))
