import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

data = load_diabetes()

X_train, X_test, y_train, y_test = train_test_split(
    data.data,
    data.target,
    test_size=0.2,
    random_state=2
)

alphas = [0.0001, 0.001, 0.01, 0.1, 1, 10, 100, 1000]

all_coefficients = []
scores = []

for alpha in alphas:
    model = Ridge(alpha=alpha)
    model.fit(X_train, y_train)

    all_coefficients.append(model.coef_)
    scores.append(r2_score(y_test, model.predict(X_test)))

all_coefficients = np.array(all_coefficients)

plt.figure(figsize=(10, 6))

for i, feature in enumerate(data.feature_names):
    plt.plot(alphas, all_coefficients[:, i], marker="o", label=feature)

plt.xscale("log")
plt.xlabel("Alpha")
plt.ylabel("Coefficient value")
plt.title("Effect of Alpha on Ridge Coefficients")
plt.legend()
plt.show()

for alpha, score in zip(alphas, scores):
    print(f"Alpha={alpha:<10} R2={score:.4f}")