import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("20-complete-case-analysis/data_science_job.csv")

cols = [
    var for var in df.columns
    if 0 < df[var].isnull().mean() < 0.05
]

new_df = df[cols].dropna()

# Compare histograms
fig = plt.figure()
ax = fig.add_subplot(111)

df["training_hours"].hist(
    bins=50, ax=ax, density=True, color="red"
)

new_df["training_hours"].hist(
    bins=50, ax=ax, density=True, color="green", alpha=0.8
)

plt.legend(["Original", "CCA"])
plt.title("Training Hours: Original vs CCA")
plt.show()

# Compare density plots
df["training_hours"].plot.density(color="red")
new_df["training_hours"].plot.density(color="green")

plt.legend(["Original", "CCA"])
plt.title("Training Hours Density: Original vs CCA")
plt.show()