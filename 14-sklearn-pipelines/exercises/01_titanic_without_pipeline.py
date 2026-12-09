
import pickle
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Locate project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load dataset
df = pd.read_csv(BASE_DIR / "train.csv")

print("Original Dataset:")
print(df.head())

# Remove unnecessary columns
df.drop(
    columns=["PassengerId", "Name", "Ticket", "Cabin"],
    inplace=True
)

print("\nDataset after dropping unnecessary columns:")
print(df.head())

# Step 1: Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    df.drop(columns=["Survived"]),
    df["Survived"],
    test_size=0.2,
    random_state=42
)

# Step 2: Check missing values
print("\nMissing values:")
print(df.isnull().sum())

# Step 3: Impute missing values
si_age = SimpleImputer()
si_embarked = SimpleImputer(strategy="most_frequent")

X_train_age = si_age.fit_transform(X_train[["Age"]])
X_train_embarked = si_embarked.fit_transform(X_train[["Embarked"]])

X_test_age = si_age.transform(X_test[["Age"]])
X_test_embarked = si_embarked.transform(X_test[["Embarked"]])

# Step 4: One-Hot Encoding
ohe_sex = OneHotEncoder(
    sparse_output=False,
    handle_unknown="ignore"
)

ohe_embarked = OneHotEncoder(
    sparse_output=False,
    handle_unknown="ignore"
)

X_train_sex = ohe_sex.fit_transform(X_train[["Sex"]])
X_train_embarked = ohe_embarked.fit_transform(X_train_embarked)

X_test_sex = ohe_sex.transform(X_test[["Sex"]])
X_test_embarked = ohe_embarked.transform(X_test_embarked)

# Step 5: Keep remaining columns unchanged
X_train_rem = X_train.drop(
    columns=["Sex", "Age", "Embarked"]
)

X_test_rem = X_test.drop(
    columns=["Sex", "Age", "Embarked"]
)

# Step 6: Combine all transformed features
X_train_transformed = np.concatenate(
    (X_train_rem, X_train_age, X_train_sex, X_train_embarked),
    axis=1
)

X_test_transformed = np.concatenate(
    (X_test_rem, X_test_age, X_test_sex, X_test_embarked),
    axis=1
)

print("\nTransformed training shape:", X_train_transformed.shape)
print("Transformed testing shape:", X_test_transformed.shape)

# Step 7: Train Decision Tree Classifier
clf = DecisionTreeClassifier()
clf.fit(X_train_transformed, y_train)

# Step 8: Make predictions
y_pred = clf.predict(X_test_transformed)

# Evaluate model
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy)

# Step 9: Save trained objects for the prediction practicals
model_dir = BASE_DIR / "models"
model_dir.mkdir(exist_ok=True)

with open(model_dir / "ohe_sex.pkl", "wb") as file:
    pickle.dump(ohe_sex, file)

with open(model_dir / "ohe_embarked.pkl", "wb") as file:
    pickle.dump(ohe_embarked, file)

with open(model_dir / "clf.pkl", "wb") as file:
    pickle.dump(clf, file)

print("\nModel files saved successfully in the models folder.")
