
import numpy as np
import pandas as pd

# Load dataset
df = pd.read_csv("18-handling-mixed-variables/titanic.csv")

# Extract the first part of each ticket
df["ticket_cat"] = df["Ticket"].apply(
    lambda s: s.split()[0]
)

# Replace numerical-only categories with NaN
df["ticket_cat"] = np.where(
    df["ticket_cat"].str.isdigit(),
    np.nan,
    df["ticket_cat"]
)

# Display unique ticket categories
print("Unique ticket categories:")
print(df["ticket_cat"].unique())
