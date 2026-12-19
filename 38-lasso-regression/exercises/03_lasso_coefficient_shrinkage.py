import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Lasso

data = load_diabetes()

X_train, X_test, y_train, y_test = train_test_split(
    data.data,
    data.target,
    test_size=0.2,
    random_state=2
)

alphas = [
    0.0001, 0.0005, 0.001, 0.005,
    0.01, 0.1, 0.5, 1, 5, 10
]

coefficients = []

for alpha in alphas:
    model = Lasso(alpha=alpha, max_iter=100000)
    model.fit(X_train, y_train)
    coefficients.append(model.coef_)

coefficients = np.array(coefficients)

plt.figure(figsize=(12, 7))

for i, feature in enumerate(data.feature_names):
    plt.plot(
        alphas,
        coefficients[:, i],
        marker="o",
        label=feature
    )

plt.xscale("log")
plt.axhline(0, color="black")
plt.xlabel("Alpha")
plt.ylabel("Coefficient")
plt.title("Lasso Coefficient Shrinkage")
plt.legend()
plt.tight_layout()
plt.show()