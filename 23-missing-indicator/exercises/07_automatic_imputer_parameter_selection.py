
import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression

# Load dataset
df = pd.read_csv("23-missing-indicator/train.csv")

# Remove unnecessary columns
df.drop(
    columns=["PassengerId", "Name", "Ticket", "Cabin"],
    inplace=True
)

# Separate features and target
X = df.drop(columns=["Survived"])
y = df["Survived"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=2
)

# Define numerical features and preprocessing
numerical_features = ["Age", "Fare"]

numerical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Define categorical features and preprocessing
categorical_features = ["Embarked", "Sex"]

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("ohe", OneHotEncoder(handle_unknown="ignore"))
])

# Combine preprocessing steps
preprocessor = ColumnTransformer(transformers=[
    ("num", numerical_transformer, numerical_features),
    ("cat", categorical_transformer, categorical_features)
])

# Create complete pipeline
clf = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression())
])

# Define hyperparameter combinations
param_grid = {
    "preprocessor__num__imputer__strategy": ["mean", "median"],
    "preprocessor__cat__imputer__strategy": ["most_frequent", "constant"],
    "classifier__C": [0.1, 1.0, 10, 100]
}

# Perform grid search with 10-fold cross-validation
grid_search = GridSearchCV(
    clf,
    param_grid,
    cv=10
)

# Train and search for the best parameters
grid_search.fit(X_train, y_train)

# Display best parameters
print("Best parameters:")
print(grid_search.best_params_)

# Display best cross-validation score
print("\nInternal CV score:")
print(f"{grid_search.best_score_:.3f}")

# Display all parameter combinations ranked by score
cv_results = pd.DataFrame(grid_search.cv_results_)
cv_results = cv_results.sort_values(
    "mean_test_score",
    ascending=False
)

print("\nTop parameter combinations:")
print(
    cv_results[
        [
            "param_classifier__C",
            "param_preprocessor__cat__imputer__strategy",
            "param_preprocessor__num__imputer__strategy",
            "mean_test_score"
        ]
    ].head(10)
)
