
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset
df = pd.read_csv("26-outlier-removal-using-zscore/placement.csv")

# Check dataset dimensions
print("Dataset shape:", df.shape)

# Display five random rows
print("\nSample records:")
print(df.sample(5))

# Plot distributions of CGPA and placement exam marks
plt.figure(figsize=(16, 5))

plt.subplot(1, 2, 1)
sns.histplot(df["cgpa"], kde=True)
plt.title("Distribution of CGPA")

plt.subplot(1, 2, 2)
sns.histplot(df["placement_exam_marks"], kde=True)
plt.title("Distribution of Placement Exam Marks")

plt.tight_layout()
plt.show()

# Check skewness of placement exam marks
print(
    "\nSkewness of placement exam marks:",
    df["placement_exam_marks"].skew()
)
