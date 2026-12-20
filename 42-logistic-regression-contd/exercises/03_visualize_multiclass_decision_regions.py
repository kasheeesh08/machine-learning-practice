import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression

data = load_iris()

X = data.data[:, [0, 2]]
y = data.target

model = LogisticRegression(max_iter=10000)
model.fit(X, y)

x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5

xx, yy = np.meshgrid(
    np.linspace(x_min, x_max, 300),
    np.linspace(y_min, y_max, 300)
)

grid = np.c_[xx.ravel(), yy.ravel()]

predictions = model.predict(grid)
regions = predictions.reshape(xx.shape)

plt.figure(figsize=(9, 6))

plt.contourf(
    xx,
    yy,
    regions,
    alpha=0.3,
    cmap="viridis"
)

scatter = plt.scatter(
    X[:, 0],
    X[:, 1],
    c=y,
    cmap="viridis",
    edgecolors="black"
)

plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.title("Softmax Logistic Regression — Iris Decision Regions")

plt.legend(
    handles=scatter.legend_elements()[0],
    labels=list(data.target_names),
    title="Species"
)

plt.show()