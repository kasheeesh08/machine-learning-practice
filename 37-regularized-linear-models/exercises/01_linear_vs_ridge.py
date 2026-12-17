import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import r2_score, mean_squared_error

X, y = load_diabetes(return_X_y=True)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=45
)

models = {
    "Linear Regression": LinearRegression(),
    "Ridge alpha=0.1": Ridge(alpha=0.1),
    "Ridge alpha=10": Ridge(alpha=10),
    "Ridge alpha=100": Ridge(alpha=100),
}

for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print(f"\n{name}")
    print("R2:", r2_score(y_test, predictions))
    print("RMSE:", np.sqrt(mean_squared_error(y_test, predictions)))
    print("Coefficients:", model.coef_)
    print("Intercept:", model.intercept_)