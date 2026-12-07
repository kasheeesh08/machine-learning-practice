
import pandas as pd
from pathlib import Path
from ydata_profiling import ProfileReport

# Get project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load dataset
df = pd.read_csv(BASE_DIR / "train.csv")

# Preview dataset
print("First 5 rows:")
print(df.head())

# Generate profiling report
profile = ProfileReport(
    df,
    title="Titanic Dataset Profiling Report",
    explorative=True
)

# Save report as HTML
profile.to_file(BASE_DIR / "output.html")

print("\nProfiling report generated successfully!")
print("Report location:", BASE_DIR / "output.html")
