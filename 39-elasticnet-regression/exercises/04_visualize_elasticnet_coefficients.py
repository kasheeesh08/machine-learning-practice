import matplotlib.pyplot as plt

from sklearn.datasets import load_diabetes
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import train_test_split

data = load_diabetes()

X_train, X_test, y_train, y_test = train_test_split(
    data.data,
    data.target,
    test_size=0.2,
    random_state=2
)

ratios = [0.1, 0.5, 0.9]

for ratio in ratios:

    coefficients = []

    alphas = [0.001, 0.005, 0.01, 0.1, 1, 10]

    for alpha in alphas:

        model = ElasticNet(
            alpha=alpha,
            l1_ratio=ratio,
            max_iter=100000
        )

        model.fit(X_train, y_train)

        coefficients.append(model.coef_)

    plt.figure(figsize=(10, 6))

    for i, feature in enumerate(data.feature_names):

        values = [coef[i] for coef in coefficients]

        plt.plot(
            alphas,
            values,
            marker="o",
            label=feature
        )

    plt.xscale("log")
    plt.axhline(0, color="black")
    plt.xlabel("Alpha")
    plt.ylabel("Coefficient")
    plt.title(f"Elastic Net Coefficients (l1_ratio={ratio})")
    plt.legend()
    plt.tight_layout()
    plt.show()