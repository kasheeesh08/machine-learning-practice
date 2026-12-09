
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as stats

from sklearn.model_selection import train_test_split

# Load dataset
df = pd.read_csv("16-power-transformer/concrete_data.csv")

# Separate features and target
X = df.drop(columns=["Strength"])
y = df.iloc[:, -1]

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Plot distributions and normal Q-Q plots
for col in X_train.columns:
    plt.figure(figsize=(14, 4))

    # Feature distribution
    plt.subplot(1, 2, 1)
    sns.histplot(X_train[col], kde=True)
    plt.title(f"Distribution of {col}")

    # Normal Q-Q plot
    plt.subplot(1, 2, 2)
    stats.probplot(X_train[col], dist="norm", plot=plt)
    plt.title(f"Q-Q Plot of {col}")

    plt.tight_layout()
    plt.show()
