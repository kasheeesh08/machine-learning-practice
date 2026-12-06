
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path

# Get project directory
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

# Load Titanic dataset
titanic = pd.read_csv(DATA_DIR / "train.csv")

# Distribution of passengers who did not survive
sns.kdeplot(
    data=titanic[titanic["Survived"] == 0],
    x="Age",
    label="Did Not Survive"
)

# Distribution of passengers who survived
sns.kdeplot(
    data=titanic[titanic["Survived"] == 1],
    x="Age",
    label="Survived"
)

# Add title and labels
plt.title("Age Distribution by Survival Status")
plt.xlabel("Age")
plt.ylabel("Density")
plt.legend()

# Display plot
plt.show()
