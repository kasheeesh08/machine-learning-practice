import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Lasso
from sklearn.metrics import r2_score

X, y = make_regression(
    n_samples=100,
    n_features=1,
    n_informative=1,
    noise=20,
    random_state=13
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

models = {
    "Linear Regression": LinearRegression(),
    "Lasso alpha=1": Lasso(alpha=1, max_iter=10000),
    "Lasso alpha=5": Lasso(alpha=5, max_iter=10000),
    "Lasso alpha=10": Lasso(alpha=10, max_iter=10000),
    "Lasso alpha=30": Lasso(alpha=30, max_iter=10000)
}

plt.scatter(X, y, label="Data")

x_plot = np.linspace(X.min(), X.max(), 200).reshape(-1, 1)

for name, model in models.items():
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    print(f"\n{name}")
    print("Coefficient:", model.coef_)
    print("Intercept:", model.intercept_)
    print("R2:", r2_score(y_test, predictions))

    plt.plot(
        x_plot,
        model.predict(x_plot),
        label=name
    )

plt.legend()
plt.title("Linear Regression vs Lasso")
plt.show()