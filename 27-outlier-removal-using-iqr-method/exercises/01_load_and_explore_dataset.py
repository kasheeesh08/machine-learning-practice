
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset
df = pd.read_csv(
    "27-outlier-removal-using-iqr-method/placement.csv"
)

# Display the first five records
print("First five records:")
print(df.head())

# Plot distributions
plt.figure(figsize=(16, 5))

plt.subplot(1, 2, 1)
sns.histplot(df["cgpa"], kde=True)
plt.title("Distribution of CGPA")

plt.subplot(1, 2, 2)
sns.histplot(df["placement_exam_marks"], kde=True)
plt.title("Distribution of Placement Exam Marks")

plt.tight_layout()
plt.show()

# Statistical summary of placement exam marks
print("\nPlacement Exam Marks Summary:")
print(df["placement_exam_marks"].describe())

# Boxplot to visualize outliers
plt.figure(figsize=(8, 4))
sns.boxplot(x=df["placement_exam_marks"])
plt.title("Boxplot of Placement Exam Marks")
plt.show()
