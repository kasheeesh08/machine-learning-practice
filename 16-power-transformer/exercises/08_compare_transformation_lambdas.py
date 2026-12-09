
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PowerTransformer

# Load dataset
df = pd.read_csv("16-power-transformer/concrete_data.csv")

# Separate features and target
X = df.drop(columns=["Strength"])
y = df.iloc[:, -1]

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Apply Box-Cox transformation
box_cox = PowerTransformer(method="box-cox")
box_cox.fit(X_train + 0.000001)

# Apply Yeo-Johnson transformation
yeo_johnson = PowerTransformer()
yeo_johnson.fit(X_train)

# Compare lambda values
comparison = pd.DataFrame({
    "cols": X_train.columns,
    "box_cox_lambdas": box_cox.lambdas_,
    "Yeo_Johnson_lambdas": yeo_johnson.lambdas_
})

print("Comparison of Box-Cox and Yeo-Johnson lambda values:")
print(comparison)
