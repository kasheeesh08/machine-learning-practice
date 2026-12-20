import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_circles
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

X, y = make_circles(
    n_samples=500,
    factor=0.1,
    noise=0.35,
    random_state=42
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

models = {
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=500,
        random_state=42
    )
}

x_range = np.linspace(X.min() - 0.5, X.max() + 0.5, 200)
xx1, xx2 = np.meshgrid(x_range, x_range)
grid = np.c_[xx1.ravel(), xx2.ravel()]

for name, model in models.items():
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    print(f"{name} accuracy:", accuracy_score(y_test, predictions))

    regions = model.predict(grid).reshape(xx1.shape)

    plt.figure(figsize=(8, 6))
    plt.contourf(xx1, xx2, regions, alpha=0.25)
    plt.scatter(X[:, 0], X[:, 1], c=y, edgecolors="black")
    plt.title(name)
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.show()