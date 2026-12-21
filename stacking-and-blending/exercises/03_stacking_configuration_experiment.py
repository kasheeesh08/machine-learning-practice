import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    StackingClassifier
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

df = pd.read_csv("stacking-and-blending/reference/heart.csv")

X = df.drop(columns=["target"])
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=8
)

estimators = [
    ("rf", RandomForestClassifier(
        n_estimators=10,
        random_state=42
    )),
    ("knn", KNeighborsClassifier(n_neighbors=10)),
    ("gbdt", GradientBoostingClassifier(random_state=42))
]

configurations = [
    {
        "name": "Logistic Regression, CV=5",
        "final_estimator": LogisticRegression(max_iter=1000),
        "cv": 5
    },
    {
        "name": "Logistic Regression, CV=10",
        "final_estimator": LogisticRegression(max_iter=1000),
        "cv": 10
    },
    {
        "name": "Random Forest, CV=5",
        "final_estimator": RandomForestClassifier(
            n_estimators=50,
            random_state=42
        ),
        "cv": 5
    }
]

for config in configurations:

    model = StackingClassifier(
        estimators=estimators,
        final_estimator=config["final_estimator"],
        cv=config["cv"]
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print(config["name"])
    print("Accuracy:", round(accuracy, 4))
    print("-" * 40)