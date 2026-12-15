
import numpy as np
import pandas as pd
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

# Standardize the features
scaler = StandardScaler()
df.iloc[:, 0:3] = scaler.fit_transform(
    df.iloc[:, 0:3]
)

# Calculate covariance matrix
covariance_matrix = np.cov([
    df.iloc[:, 0],
    df.iloc[:, 1],
    df.iloc[:, 2]
])

# Calculate eigenvalues and eigenvectors
eigen_values, eigen_vectors = np.linalg.eig(
    covariance_matrix
)

print("Covariance Matrix:")
print(covariance_matrix)

print("\nEigenvalues:")
print(eigen_values)

print("\nEigenvectors:")
print(eigen_vectors)

print("\nEigenvectors are stored as columns in the matrix.")
