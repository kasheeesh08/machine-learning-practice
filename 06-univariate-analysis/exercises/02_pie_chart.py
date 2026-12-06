
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Get project directory
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

# Load dataset
df = pd.read_csv(DATA_DIR / "train.csv")

# Create pie chart
df["Sex"].value_counts().plot(
    kind="pie",
    autopct="%.2f"
)

plt.title("Distribution of Passengers by Sex")
plt.ylabel("")

# Display plot
plt.show()
