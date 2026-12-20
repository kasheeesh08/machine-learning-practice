import matplotlib.pyplot as plt

from sklearn.datasets import make_classification
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

X, y = make_classification(
    n_samples=500,
    n_features=5,
    n_informative=5,
    n_redundant=0,
    n_clusters_per_class=1,
    random_state=42
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

models = {
    "Bagging": BaggingClassifier(
        estimator=DecisionTreeClassifier(),
        n_estimators=100,
        max_features=2,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        max_features=2,
        random_state=42
    )
}

for name, model in models.items():
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    print(f"\n{name}")
    print("Accuracy:", accuracy_score(y_test, predictions))

    if name == "Bagging":
        tree = model.estimators_[0]
    else:
        tree = model.estimators_[0]

    plt.figure(figsize=(12, 7))

    from sklearn.tree import plot_tree

    plot_tree(
        tree,
        filled=True,
        feature_names=[
            "Feature 1", "Feature 2", "Feature 3",
            "Feature 4", "Feature 5"
        ]
    )

    plt.title(f"One tree from {name}")
    plt.show()