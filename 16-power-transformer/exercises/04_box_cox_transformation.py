
import pandas as pd

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import PowerTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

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
pt = PowerTransformer(method="box-cox")

X_train_transformed = pt.fit_transform(X_train + 0.000001)
X_test_transformed = pt.transform(X_test + 0.000001)

# Display lambda values learned for each feature
print("Box-Cox lambda values:")
print(pt.lambdas_)

# Train Linear Regression on transformed features
lr = LinearRegression()
lr.fit(X_train_transformed, y_train)

# Evaluate model
y_pred = lr.predict(X_test_transformed)

print("\nR2 Score after Box-Cox transformation:")
print(r2_score(y_test, y_pred))

# Cross-validation on transformed features
X_transformed = pt.fit_transform(X + 0.000001)

scores = cross_val_score(
    LinearRegression(), X_transformed, y, scoring="r2"
)

print("\nCross-validation R2 scores:", scores)
print("Mean Cross-validation R2 Score:", scores.mean())
