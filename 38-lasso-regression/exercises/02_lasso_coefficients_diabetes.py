import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Lasso
from sklearn.metrics import r2_score

data = load_diabetes()

X_train, X_test, y_train, y_test = train_test_split(
    data.data,
    data.target,
    test_size=0.2,
    random_state=2
)

alphas = [0, 0.1, 1, 10]

for alpha in alphas:
    if alpha == 0:
        model = LinearRegression()
    else:
        model = Lasso(alpha=alpha, max_iter=100000)

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print(f"\nAlpha = {alpha}")
    print("R2:", r2_score(y_test, predictions))
    print("Coefficients:")

    for feature, coef in zip(data.feature_names, model.coef_):
        print(f"{feature}: {coef:.4f}")

    plt.figure(figsize=(9, 4))
    plt.bar(data.feature_names, model.coef_)
    plt.xticks(rotation=45)
    plt.title(f"Coefficients at alpha={alpha}")
    plt.tight_layout()
    plt.show()