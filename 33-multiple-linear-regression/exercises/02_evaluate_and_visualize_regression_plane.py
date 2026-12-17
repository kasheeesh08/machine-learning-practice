
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Generate synthetic data
X, y = make_regression(
    n_samples=100,
    n_features=2,
    n_informative=2,
    n_targets=1,
    noise=50
)

df = pd.DataFrame({
    "feature1": X[:, 0],
    "feature2": X[:, 1],
    "target": y
})

# Split the data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=3
)

# Train model
lr = LinearRegression()
lr.fit(X_train, y_train)

# Predict
y_pred = lr.predict(X_test)

# Evaluate model
print("MAE:", mean_absolute_error(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# Display learned parameters
print("\nCoefficients:", lr.coef_)
print("Intercept:", lr.intercept_)

# Create a grid for the regression plane
x = np.linspace(-5, 5, 10)
y_grid = np.linspace(-5, 5, 10)

xGrid, yGrid = np.meshgrid(x, y_grid)

# Prepare grid points for prediction
final = np.vstack((
    xGrid.ravel(),
    yGrid.ravel()
)).T

# Predict target values for the grid
z = lr.predict(final).reshape(10, 10)

# Visualize observations and regression plane
fig = px.scatter_3d(
    df,
    x="feature1",
    y="feature2",
    z="target",
    title="Multiple Linear Regression Plane"
)

fig.add_trace(
    go.Surface(
        x=x,
        y=y_grid,
        z=z,
        opacity=0.6,
        name="Regression Plane"
    )
)

fig.show()
