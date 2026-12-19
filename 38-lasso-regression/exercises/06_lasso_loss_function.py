import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_regression
from sklearn.linear_model import LinearRegression

X, y = make_regression(
    n_samples=100,
    n_features=1,
    n_informative=1,
    noise=20,
    random_state=13
)

model = LinearRegression()
model.fit(X, y)

# Use the fitted intercept and examine candidate slopes.
intercept = model.intercept_
slopes = np.linspace(-45, 100, 300)
alphas = [0, 100, 500, 1000, 2500, 4500]

plt.figure(figsize=(10, 6))

for alpha in alphas:
    losses = []

    for slope in slopes:
        predictions = slope * X.ravel() + intercept
        error = np.sum((y - predictions) ** 2)

        # L1 penalty on the slope
        loss = error + alpha * abs(slope)
        losses.append(loss)

    plt.plot(slopes, losses, label=f"Alpha={alpha}")

plt.xlabel("Candidate slope")
plt.ylabel("Loss")
plt.title("Effect of L1 Regularization on Loss")
plt.legend()
plt.show()