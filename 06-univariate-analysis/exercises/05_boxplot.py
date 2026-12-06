
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path

# Get project directory
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

# Load dataset
df = pd.read_csv(DATA_DIR / "train.csv")

# Create boxplot
sns.boxplot(x=df["Age"])

# Add title and label
plt.title("Boxplot of Passenger Ages")
plt.xlabel("Age")

# Display plot
plt.show()
