
import pandas as pd
import plotly.express as px

from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Generate synthetic regression data
X, y = make_regression(
    n_samples=100,
    n_features=2,
    n_informative=2,
    n_targets=1,
    noise=50
)

# Create a DataFrame
df = pd.DataFrame({
    "feature1": X[:, 0],
    "feature2": X[:, 1],
    "target": y
})

print("Dataset shape:", df.shape)
print("\nFirst five records:")
print(df.head())

# Visualize the three-dimensional data
fig = px.scatter_3d(
    df,
    x="feature1",
    y="feature2",
    z="target",
    title="Multiple Linear Regression Dataset"
)
fig.show()

# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=3
)

# Train the model
lr = LinearRegression()
lr.fit(X_train, y_train)

# Predict
y_pred = lr.predict(X_test)

print("\nModel training completed.")
print("Actual values:", y_test[:5])
print("Predicted values:", y_pred[:5])
