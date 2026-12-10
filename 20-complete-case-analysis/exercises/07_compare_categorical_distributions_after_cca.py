import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("20-complete-case-analysis/data_science_job.csv")

cols = [
    var for var in df.columns
    if 0 < df[var].isnull().mean() < 0.05
]

new_df = df[cols].dropna()

# Compare enrolled_university proportions
original = df["enrolled_university"].value_counts() / len(df)
cca = new_df["enrolled_university"].value_counts() / len(new_df)

comparison = pd.concat(
    [original, cca],
    axis=1,
    keys=["Original", "CCA"]
)

print("Enrolled University:")
print(comparison)

comparison.plot(kind="bar")
plt.title("Enrolled University: Original vs CCA")
plt.ylabel("Proportion")
plt.show()

# Compare education_level proportions
original = df["education_level"].value_counts() / len(df)
cca = new_df["education_level"].value_counts() / len(new_df)

comparison = pd.concat(
    [original, cca],
    axis=1,
    keys=["Original", "CCA"]
)

print("\nEducation Level:")
print(comparison)

comparison.plot(kind="bar")
plt.title("Education Level: Original vs CCA")
plt.ylabel("Proportion")
plt.show()