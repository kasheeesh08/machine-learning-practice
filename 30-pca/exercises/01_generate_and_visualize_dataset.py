
import numpy as np
import pandas as pd
import plotly.express as px

# Set random seed
np.random.seed(23)

# Generate samples for Class 1
mu_vec1 = np.array([0, 0, 0])
cov_mat1 = np.array([
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1]
])

class1_sample = np.random.multivariate_normal(
    mu_vec1, cov_mat1, 20
)

df = pd.DataFrame(
    class1_sample,
    columns=["feature1", "feature2", "feature3"]
)

df["target"] = 1

# Generate samples for Class 2
mu_vec2 = np.array([1, 1, 1])

cov_mat2 = np.array([
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1]
])

class2_sample = np.random.multivariate_normal(
    mu_vec2, cov_mat2, 20
)

df1 = pd.DataFrame(
    class2_sample,
    columns=["feature1", "feature2", "feature3"]
)

df1["target"] = 0

# Combine both classes
df = pd.concat([df, df1], ignore_index=True)

# Shuffle the observations
df = df.sample(40)

print("First five records:")
print(df.head())

print("\nDataset shape:", df.shape)

print("\nClass distribution:")
print(df["target"].value_counts())

# Visualize the three-dimensional dataset
fig = px.scatter_3d(
    df,
    x="feature1",
    y="feature2",
    z="feature3",
    color=df["target"].astype(str),
    title="3D Visualization of Generated Dataset"
)

fig.show()
