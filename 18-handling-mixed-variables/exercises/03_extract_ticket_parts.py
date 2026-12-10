
import numpy as np
import pandas as pd

# Load dataset
df = pd.read_csv("18-handling-mixed-variables/titanic.csv")

# Extract the last part of the ticket as a number
df["ticket_num"] = df["Ticket"].apply(
    lambda s: s.split()[-1]
)

df["ticket_num"] = pd.to_numeric(
    df["ticket_num"],
    errors="coerce",
    downcast="integer"
)

# Extract the first part of the ticket as a category
df["ticket_cat"] = df["Ticket"].apply(
    lambda s: s.split()[0]
)

df["ticket_cat"] = np.where(
    df["ticket_cat"].str.isdigit(),
    np.nan,
    df["ticket_cat"]
)

# Display original and extracted columns
print("Ticket extraction results:")
print(df[["Ticket", "ticket_num", "ticket_cat"]].head(20))

# Display unique ticket categories
print("\nUnique ticket categories:")
print(df["ticket_cat"].unique())
