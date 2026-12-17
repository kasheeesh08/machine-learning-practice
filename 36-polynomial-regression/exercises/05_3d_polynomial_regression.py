
import numpy as np
import plotly.graph_objects as go

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import r2_score

# Generate two input features
np.random.seed(42)

x = 7 * np.random.rand(100, 1) - 2.8
y = 7 * np.random.rand(100, 1) - 2.8

# Generate nonlinear target
z = (
    x**2 + y**2
    + 0.2 * x + 0.2 * y
    + 0.1 * x * y + 2
    + np.random.randn(100, 1)
)

X_multi = np.column_stack((x.ravel(), y.ravel()))

# Create grid for visualization
x_input = np.linspace(x.min(), x.max(), 30)
y_input = np.linspace(y.min(), y.max(), 30)

xGrid, yGrid = np.meshgrid(x_input, y_input)

grid = np.column_stack((
    xGrid.ravel(),
    yGrid.ravel()
))

# 1. Ordinary Linear Regression
lr = LinearRegression()
lr.fit(X_multi, z.ravel())

z_linear = lr.predict(grid).reshape(xGrid.shape)

print("Linear Regression R2:", r2_score(
    z.ravel(), lr.predict(X_multi)
))

# 2. Polynomial Regression
poly = PolynomialFeatures(degree=2, include_bias=False)

X_poly = poly.fit_transform(X_multi)
grid_poly = poly.transform(grid)

poly_lr = LinearRegression()
poly_lr.fit(X_poly, z.ravel())

z_poly = poly_lr.predict(grid_poly).reshape(xGrid.shape)

print("Polynomial Regression R2:", r2_score(
    z.ravel(), poly_lr.predict(X_poly)
))

print("\nPolynomial feature names:")
print(poly.get_feature_names_out(["x", "y"]))

# Visualize actual data and polynomial regression surface
fig = go.Figure()

fig.add_trace(
    go.Scatter3d(
        x=x.ravel(),
        y=y.ravel(),
        z=z.ravel(),
        mode="markers",
        name="Actual data"
    )
)

fig.add_trace(
    go.Surface(
        x=x_input,
        y=y_input,
        z=z_poly,
        opacity=0.7,
        name="Polynomial Regression Surface"
    )
)

fig.update_layout(
    title="3D Polynomial Regression",
    scene=dict(
        xaxis_title="X",
        yaxis_title="Y",
        zaxis_title="Z"
    )
)

fig.show()

# Compare with the ordinary linear regression surface
fig2 = go.Figure()

fig2.add_trace(
    go.Scatter3d(
        x=x.ravel(),
        y=y.ravel(),
        z=z.ravel(),
        mode="markers",
        name="Actual data"
    )
)

fig2.add_trace(
    go.Surface(
        x=x_input,
        y=y_input,
        z=z_linear,
        opacity=0.7,
        name="Linear Regression Surface"
    )
)

fig2.update_layout(
    title="3D Ordinary Linear Regression",
    scene=dict(
        xaxis_title="X",
        yaxis_title="Y",
        zaxis_title="Z"
    )
)

fig2.show()
