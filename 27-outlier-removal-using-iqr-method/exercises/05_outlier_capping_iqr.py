
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset
df = pd.read_csv(
    "27-outlier-removal-using-iqr-method/placement.csv"
)

# Calculate IQR boundaries
percentile25 = df["placement_exam_marks"].quantile(0.25)
percentile75 = df["placement_exam_marks"].quantile(0.75)

iqr = percentile75 - percentile25

upper_limit = percentile75 + 1.5 * iqr
lower_limit = percentile25 - 1.5 * iqr

print("Upper limit:", upper_limit)
print("Lower limit:", lower_limit)

# Create a copy of the original dataset
new_df_cap = df.copy()

# Cap upper and lower outliers
new_df_cap["placement_exam_marks"] = np.where(
    new_df_cap["placement_exam_marks"] > upper_limit,
    upper_limit,
    np.where(
        new_df_cap["placement_exam_marks"] < lower_limit,
        lower_limit,
        new_df_cap["placement_exam_marks"]
    )
)

print("\nOriginal dataset shape:", df.shape)
print("Dataset shape after capping:", new_df_cap.shape)

# Compare distributions before and after capping
plt.figure(figsize=(16, 8))

plt.subplot(2, 2, 1)
sns.histplot(df["placement_exam_marks"], kde=True)
plt.title("Before Capping - Distribution")

plt.subplot(2, 2, 2)
sns.boxplot(x=df["placement_exam_marks"])
plt.title("Before Capping - Boxplot")

plt.subplot(2, 2, 3)
sns.histplot(new_df_cap["placement_exam_marks"], kde=True)
plt.title("After Capping - Distribution")

plt.subplot(2, 2, 4)
sns.boxplot(x=new_df_cap["placement_exam_marks"])
plt.title("After Capping - Boxplot")

plt.tight_layout()
plt.show()
