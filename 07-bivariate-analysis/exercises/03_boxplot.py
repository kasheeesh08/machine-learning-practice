
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path

# Get project directory
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

# Load Titanic dataset
titanic = pd.read_csv(DATA_DIR / "train.csv")

# Create box plot
sns.boxplot(
    data=titanic,
    x="Sex",
    y="Age",
    hue="Survived"
)

# Add title and labels
plt.title("Age Distribution by Sex and Survival Status")
plt.xlabel("Sex")
plt.ylabel("Age")

# Display plot
plt.show()
