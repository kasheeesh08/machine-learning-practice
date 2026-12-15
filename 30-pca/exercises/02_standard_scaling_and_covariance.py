
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# Generate the original dataset
np.random.seed(23)

mu_vec1 = np.array([0, 0, 0])
cov_mat1 = np.eye(3)

class1_sample = np.random.multivariate_normal(
    mu_vec1, cov_mat1, 20
)

df = pd.DataFrame(
    class1_sample,
    columns=["feature1", "feature2", "feature3"]
)
df["target"] = 1

mu_vec2 = np.array([1, 1, 1])
cov_mat2 = np.eye(3)

class2_sample = np.random.multivariate_normal(
    mu_vec2, cov_mat2, 20
)

df1 = pd.DataFrame(
    class2_sample,
    columns=["feature1", "feature2", "feature3"]
)
df1["target"] = 0

df = pd.concat([df, df1], ignore_index=True)
df = df.sample(40)

# Step 1: Standard Scaling
scaler = StandardScaler()

df.iloc[:, 0:3] = scaler.fit_transform(
    df.iloc[:, 0:3]
)

print("Scaled dataset:")
print(df.head())

# Step 2: Calculate covariance matrix
covariance_matrix = np.cov([
    df.iloc[:, 0],
    df.iloc[:, 1],
    df.iloc[:, 2]
])

print("\nCovariance Matrix:")
print(covariance_matrix)
