from sklearn.datasets import load_diabetes
from sklearn.linear_model import (
    LinearRegression,
    Ridge,
    Lasso,
    ElasticNet
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

X, y = load_diabetes(return_X_y=True)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=2
)

models = {
    "Linear Regression": LinearRegression(),

    "Ridge": Ridge(alpha=0.1),

    "Lasso": Lasso(alpha=0.01, max_iter=100000),

    "Elastic Net": ElasticNet(
        alpha=0.005,
        l1_ratio=0.9,
        max_iter=100000
    )
}

for name, model in models.items():

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    score = r2_score(y_test, predictions)

    print(f"\n{name}")
    print("R2 Score:", score)
    print("Intercept:", model.intercept_)
    print("Coefficients:", model.coef_)