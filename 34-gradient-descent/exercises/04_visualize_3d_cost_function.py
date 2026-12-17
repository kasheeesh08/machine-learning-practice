
import numpy as np
import plotly.graph_objects as go

from sklearn.datasets import make_regression

# Generate dataset
X, y = make_regression(
    n_samples=100,
    n_features=1,
    n_informative=1,
    n_targets=1,
    noise=20,
    random_state=13
)

X = X.ravel()

# Create slope and intercept values
m_arr = np.linspace(-150, 150, 10)
b_arr = np.linspace(-150, 150, 10)

mGrid, bGrid = np.meshgrid(m_arr, b_arr)

final = np.vstack((
    mGrid.ravel(),
    bGrid.ravel()
)).T

# Calculate cost for each parameter combination
z_arr = []

for m_value, b_value in final:
    cost = np.sum(
        (y - m_value * X - b_value) ** 2
    )
    z_arr.append(cost)

z_arr = np.array(z_arr).reshape(10, 10)

# Gradient descent initialization from original notebook
b = 150
m = -127.82
lr = 0.001
epochs = 30

all_b = []
all_m = []
all_cost = []

# Perform gradient descent
for i in range(epochs):

    slope_b = 0
    slope_m = 0
    cost = 0

    for j in range(len(X)):

        error = y[j] - m * X[j] - b

        slope_b += -2 * error
        slope_m += -2 * error * X[j]

        cost += error ** 2

    b = b - lr * slope_b
    m = m - lr * slope_m

    all_b.append(b)
    all_m.append(m)
    all_cost.append(cost)

# Plot the cost surface and descent path
fig = go.Figure()

fig.add_trace(
    go.Surface(
        x=m_arr,
        y=b_arr,
        z=z_arr,
        colorscale="Viridis",
        opacity=0.8,
        name="Cost Surface"
    )
)

fig.add_trace(
    go.Scatter3d(
        x=all_m,
        y=all_b,
        z=all_cost,
        mode="lines+markers",
        name="Gradient Descent Path",
        line=dict(color="red", width=5)
    )
)

fig.update_layout(
    title="Gradient Descent on 3D Cost Function",
    scene=dict(
        xaxis_title="Slope (m)",
        yaxis_title="Intercept (b)",
        zaxis_title="Cost"
    )
)

fig.show()

# Contour visualization
fig2 = go.Figure(
    data=go.Contour(
        x=m_arr,
        y=b_arr,
        z=z_arr,
        colorscale="Viridis"
    )
)

fig2.add_trace(
    go.Scatter(
        x=all_m,
        y=all_b,
        mode="lines+markers",
        name="Descent Path",
        line=dict(color="red", width=3)
    )
)

fig2.update_layout(
    title="Gradient Descent on Cost Contours",
    xaxis_title="Slope (m)",
    yaxis_title="Intercept (b)"
)

fig2.show()
