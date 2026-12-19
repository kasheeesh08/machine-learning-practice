from sklearn.datasets import load_diabetes
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

X, y = load_diabetes(return_X_y=True)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=2
)

alphas = [0.0001, 0.001, 0.005, 0.01, 0.1, 1, 10]

for alpha in alphas:

    model = ElasticNet(
        alpha=alpha,
        l1_ratio=0.5,
        max_iter=100000
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    print(f"\nAlpha: {alpha}")
    print("R2:", r2_score(y_test, predictions))
    print("Coefficients:", model.coef_)
    print("Zero coefficients:", sum(model.coef_ == 0))