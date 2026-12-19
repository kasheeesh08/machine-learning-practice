import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import Lasso
from mlxtend.evaluate import bias_variance_decomp

np.random.seed(42)

m = 100
X = 5 * np.random.rand(m, 1) - 2
y = 0.7 * X**2 - 2 * X + 3 + np.random.randn(m)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=2
)

poly = PolynomialFeatures(degree=10)

X_train = poly.fit_transform(X_train)
X_test = poly.transform(X_test)

alphas = np.linspace(0.1, 30, 30)

losses = []
biases = []
variances = []

for alpha in alphas:
    model = Lasso(alpha=alpha, max_iter=200000)

    avg_loss, avg_bias, avg_variance = bias_variance_decomp(
        model,
        X_train,
        y_train,
        X_test,
        y_test,
        loss="mse",
        random_seed=123
    )

    losses.append(avg_loss)
    biases.append(avg_bias)
    variances.append(avg_variance)

plt.plot(alphas, losses, label="Loss")
plt.plot(alphas, biases, label="Bias")
plt.plot(alphas, variances, label="Variance")

plt.xlabel("Alpha")
plt.ylabel("Value")
plt.title("Effect of Lasso Regularization on Bias and Variance")
plt.legend()
plt.show()