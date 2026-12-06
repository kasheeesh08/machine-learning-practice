
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path

# Get project directory
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

# Load Titanic dataset
titanic = pd.read_csv(DATA_DIR / "train.csv")

# Create cross-tabulation
parch_survival = pd.crosstab(
    titanic["Parch"],
    titanic["Survived"]
)

print("Parch vs Survival:")
print(parch_survival)

# Create clustermap
sns.clustermap(
    parch_survival,
    annot=True,
    fmt="d",
    cmap="viridis"
)

plt.show()
