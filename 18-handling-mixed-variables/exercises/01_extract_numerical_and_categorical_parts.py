
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("18-handling-mixed-variables/titanic.csv")

# Explore the number column
print("Unique values:")
print(df["number"].unique())

# Plot value counts
ax = df["number"].value_counts().plot.bar()
ax.set_title("Passengers travelling with")
plt.tight_layout()
plt.show()

# Extract numerical part
df["number_numerical"] = pd.to_numeric(
    df["number"],
    errors="coerce",
    downcast="integer"
)

# Extract categorical part
df["number_categorical"] = np.where(
    df["number_numerical"].isnull(),
    df["number"],
    np.nan
)

# Display results
print("\nOriginal and extracted columns:")
print(df[["number", "number_numerical", "number_categorical"]].head(10))
