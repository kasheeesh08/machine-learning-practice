import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.tree import DecisionTreeClassifier

# Original notebook's small dataset
df = pd.DataFrame({
    "X1": [1, 2, 3, 4, 5, 6, 6, 7, 9, 9],
    "X2": [5, 3, 6, 8, 1, 9, 5, 8, 9, 2],
    "label": [1, 1, 0, 1, 0, 1, 0, 1, 0, 0]
})

X = df[["X1", "X2"]].values
y = df["label"].values

# Convert labels to -1 and +1 for AdaBoost mathematics
y_signed = np.where(y == 1, 1, -1)

# Initially equal sample weights
weights = np.ones(len(y)) / len(y)


def calculate_model_weight(error):
    if error <= 0 or error >= 0.5:
        raise ValueError("Weak learner error must be between 0 and 0.5.")
    return 0.5 * np.log((1 - error) / error)


# Train first weak learner
model = DecisionTreeClassifier(max_depth=1, random_state=42)
model.fit(X, y, sample_weight=weights)

predictions = model.predict(X)
predictions_signed = np.where(predictions == 1, 1, -1)

# Calculate weighted error
error = np.sum(weights * (y != predictions))
alpha = calculate_model_weight(error)

# Update and normalize sample weights
weights = weights * np.exp(-alpha * y_signed * predictions_signed)
weights = weights / weights.sum()

df["prediction"] = predictions
df["initial_weight"] = 1 / len(y)
df["updated_weight"] = weights

print("Weighted error:", error)
print("Learner weight (alpha):", alpha)
print("\nUpdated sample weights:")
print(df[["X1", "X2", "label", "prediction",
          "initial_weight", "updated_weight"]])

print("\nSum of updated weights:", weights.sum())

plt.figure(figsize=(8, 5))
plt.scatter(
    X[:, 0],
    X[:, 1],
    s=weights * 1500,
    c=y,
    cmap="coolwarm",
    edgecolors="black"
)
plt.title("Sample Weights After First Weak Learner")
plt.xlabel("X1")
plt.ylabel("X2")
plt.show()