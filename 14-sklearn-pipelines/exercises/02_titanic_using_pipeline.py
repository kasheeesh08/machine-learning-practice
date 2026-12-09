
import pickle
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Locate project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load dataset
df = pd.read_csv(BASE_DIR / "train.csv")

# Drop unnecessary columns
df.drop(
    columns=["PassengerId", "Name", "Ticket", "Cabin"],
    inplace=True
)

# Step 1: Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    df.drop(columns=["Survived"]),
    df["Survived"],
    test_size=0.2,
    random_state=42
)

# Step 2: Imputation
trf1 = ColumnTransformer(
    transformers=[
        ("impute_age", SimpleImputer(), ["Age"]),
        ("impute_embarked", SimpleImputer(strategy="most_frequent"), ["Embarked"])
    ],
    remainder="passthrough"
)

# Step 3: One-Hot Encoding
# After trf1, the column order is:
# Age, Embarked, Pclass, Sex, SibSp, Parch, Fare
trf2 = ColumnTransformer(
    transformers=[
        (
            "ohe_sex_embarked",
            OneHotEncoder(
                sparse_output=False,
                handle_unknown="ignore"
            ),
            [3, 1]
        )
    ],
    remainder="passthrough"
)

# Step 4: Scaling
trf3 = ColumnTransformer(
    transformers=[
        ("scale", MinMaxScaler(), slice(0, 10))
    ]
)

# Step 5: Feature selection
trf4 = SelectKBest(score_func=chi2, k=8)

# Step 6: Model
trf5 = DecisionTreeClassifier()

# Create Pipeline
pipe = Pipeline([
    ("trf1", trf1),
    ("trf2", trf2),
    ("trf3", trf3),
    ("trf4", trf4),
    ("trf5", trf5)
])

# Alternative syntax demonstrated in the notebook
pipe_alternative = make_pipeline(trf1, trf2, trf3, trf4, trf5)

# Step 7: Train Pipeline
pipe.fit(X_train, y_train)

# Step 8: Display Pipeline steps
print("Pipeline steps:")
print(pipe.named_steps)

# Step 9: Make predictions
y_pred = pipe.predict(X_test)

print("\nModel Accuracy:")
print(accuracy_score(y_test, y_pred))

# Step 10: Cross-validation
cv_score = cross_val_score(
    pipe,
    X_train,
    y_train,
    cv=5,
    scoring="accuracy"
).mean()

print("\nMean Cross-Validation Accuracy:", cv_score)

# Step 11: GridSearchCV
params = {
    "trf5__max_depth": [1, 2, 3, 4, 5, None]
}

grid = GridSearchCV(
    pipe,
    params,
    cv=5,
    scoring="accuracy"
)

grid.fit(X_train, y_train)

print("\nBest Cross-Validation Score:", grid.best_score_)
print("Best Parameters:", grid.best_params_)

# Step 12: Save trained Pipeline
model_dir = BASE_DIR / "models"
model_dir.mkdir(exist_ok=True)

with open(model_dir / "pipe.pkl", "wb") as file:
    pickle.dump(grid.best_estimator_, file)

print("\nTrained Pipeline saved successfully.")
