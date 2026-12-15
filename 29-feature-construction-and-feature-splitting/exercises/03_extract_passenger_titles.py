
import pandas as pd

# Load the complete Titanic dataset
df = pd.read_csv(
    "29-feature-construction-and-feature-splitting/train.csv"
)

# Display passenger names
print("Passenger names:")
print(df["Name"].head())

# Extract passenger titles from names
df["Title"] = (
    df["Name"]
    .str.split(", ", expand=True)[1]
    .str.split(".", expand=True)[0]
)

print("\nPassenger names with extracted titles:")
print(df[["Name", "Title"]].head(10))

# Calculate survival rate for each title
survival_by_title = (
    df.groupby("Title")["Survived"]
    .mean()
    .sort_values(ascending=False)
)

print("\nSurvival rate by passenger title:")
print(survival_by_title)

# Create Is_Married feature
df["Is_Married"] = 0

df.loc[df["Title"] == "Mrs", "Is_Married"] = 1

print("\nPassenger title and marital status feature:")
print(df[["Name", "Title", "Is_Married"]].head(15))

# Check the new feature distribution
print("\nIs_Married value counts:")
print(df["Is_Married"].value_counts())
