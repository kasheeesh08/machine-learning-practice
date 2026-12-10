
import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("18-handling-mixed-variables/titanic.csv")

# Explore unique cabin values
print("Unique Cabin values:")
print(df["Cabin"].unique())

# Extract numerical part
df["cabin_num"] = df["Cabin"].str.extract(r"(\d+)")

# Extract categorical part (first letter)
df["cabin_cat"] = df["Cabin"].str[0]

# Display extracted columns
print("\nExtracted Cabin information:")
print(df[["Cabin", "cabin_num", "cabin_cat"]].head(20))

# Visualize cabin category frequencies
df["cabin_cat"].value_counts().plot(kind="bar")
plt.title("Cabin Category Frequencies")
plt.xlabel("Cabin Category")
plt.ylabel("Count")
plt.tight_layout()
plt.show()
