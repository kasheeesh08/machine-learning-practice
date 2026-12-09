
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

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

# Apply Yeo-Johnson transformation
pt = PowerTransformer()
X_train_transformed = pt.fit_transform(X_train)

# Convert transformed data into a DataFrame
X_train_transformed = pd.DataFrame(
    X_train_transformed, columns=X_train.columns
)

# Compare distributions before and after transformation
for col in X_train.columns:
    plt.figure(figsize=(14, 4))

    # Before transformation
    plt.subplot(1, 2, 1)
    sns.histplot(X_train[col], kde=True)
    plt.title(f"Before Yeo-Johnson: {col}")

    # After transformation
    plt.subplot(1, 2, 2)
    sns.histplot(X_train_transformed[col], kde=True)
    plt.title(f"After Yeo-Johnson: {col}")

    plt.tight_layout()
    plt.show()
