
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

# Load dataset
BASE_DIR = Path(__file__).resolve().parent.parent

df = pd.read_csv(
    BASE_DIR / "wine_data.csv",
    header=None,
    usecols=[0, 1, 2]
)

# Assign column names
df.columns = ["Class label", "Alcohol", "Malic acid"]

# Display dataset
print("First 5 rows:")
print(df.head())

print("\nDataset shape:")
print(df.shape)

print("\nDataset information:")
print(df.info())

print("\nClass distribution:")
print(df["Class label"].value_counts())

# Visualize Alcohol distribution
sns.kdeplot(df["Alcohol"])
plt.title("Alcohol Distribution")
plt.show()

# Visualize Malic acid distribution
sns.kdeplot(df["Malic acid"])
plt.title("Malic Acid Distribution")
plt.show()

# Scatter plot of Alcohol vs Malic acid
color_dict = {
    1: "red",
    3: "green",
    2: "blue"
}

sns.scatterplot(
    x=df["Alcohol"],
    y=df["Malic acid"],
    hue=df["Class label"],
    palette=color_dict
)

plt.title("Alcohol vs Malic Acid")
plt.show()
