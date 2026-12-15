
import numpy as np
import pandas as pd
import plotly.express as px
from sklearn.preprocessing import StandardScaler

# Generate the original dataset
np.random.seed(23)

class1_sample = np.random.multivariate_normal(
    np.array([0, 0, 0]),
    np.eye(3),
    20
)

df = pd.DataFrame(
    class1_sample,
    columns=["feature1", "feature2", "feature3"]
)
df["target"] = 1

class2_sample = np.random.multivariate_normal(
    np.array([1, 1, 1]),
    np.eye(3),
    20
)

df1 = pd.DataFrame(
    class2_sample,
    columns=["feature1", "feature2", "feature3"]
)
df1["target"] = 0

df = pd.concat([df, df1], ignore_index=True)
df = df.sample(40)

# Step 1: Standardize the features
scaler = StandardScaler()

scaled_features = scaler.fit_transform(
    df.iloc[:, 0:3]
)

# Step 2: Calculate covariance matrix
covariance_matrix = np.cov(
    scaled_features.T
)

# Step 3: Calculate eigenvalues and eigenvectors
eigen_values, eigen_vectors = np.linalg.eigh(
    covariance_matrix
)

# Step 4: Sort eigenvalues in descending order
sorted_indices = np.argsort(eigen_values)[::-1]

eigen_values = eigen_values[sorted_indices]
eigen_vectors = eigen_vectors[:, sorted_indices]

print("Sorted eigenvalues:")
print(eigen_values)

# Step 5: Select the two principal components
pc = eigen_vectors[:, :2]

print("\nSelected principal components:")
print(pc)

# Step 6: Project original standardized data
transformed_data = np.dot(
    scaled_features,
    pc
)

new_df = pd.DataFrame(
    transformed_data,
    columns=["PC1", "PC2"]
)

new_df["target"] = df["target"].values

print("\nTransformed dataset:")
print(new_df.head())

# Step 7: Visualize the reduced two-dimensional data
fig = px.scatter(
    new_df,
    x="PC1",
    y="PC2",
    color=new_df["target"].astype(str),
    title="Dataset After PCA",
    color_discrete_sequence=px.colors.qualitative.G10
)

fig.show()

# Calculate explained variance ratio
explained_variance_ratio = (
    eigen_values / eigen_values.sum()
)

print("\nExplained variance ratio:")
print(explained_variance_ratio)

print(
    "\nVariance retained by two components:",
    explained_variance_ratio[:2].sum()
)
