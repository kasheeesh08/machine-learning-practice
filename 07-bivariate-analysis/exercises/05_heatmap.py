
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path

# Get project directory
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

# Load Titanic dataset
titanic = pd.read_csv(DATA_DIR / "train.csv")

# Create a cross-tabulation
survival_table = pd.crosstab(
    titanic["Pclass"],
    titanic["Survived"]
)

print("Passenger Class vs Survival:")
print(survival_table)

# Create heatmap
sns.heatmap(survival_table, annot=True, fmt="d")

plt.title("Passenger Class vs Survival")
plt.xlabel("Survival Status")
plt.ylabel("Passenger Class")

plt.show()

# Calculate survival percentage by embarkation port
survival_percentage = (
    titanic.groupby("Embarked")["Survived"].mean() * 100
)

print("\nSurvival Percentage by Embarkation Port:")
print(survival_percentage)
