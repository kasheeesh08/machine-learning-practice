
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path

# Get project directory
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

# Load Titanic dataset
titanic = pd.read_csv(DATA_DIR / "train.csv")

# Create bar plot
sns.barplot(
    data=titanic,
    x="Pclass",
    y="Age",
    hue="Sex"
)

# Add title and labels
plt.title("Average Passenger Age by Class and Sex")
plt.xlabel("Passenger Class")
plt.ylabel("Average Age")

# Display plot
plt.show()
