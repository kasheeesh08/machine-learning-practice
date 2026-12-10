
import datetime
import numpy as np
import pandas as pd

# Load orders dataset
date = pd.read_csv("19-handling-date-and-time/orders.csv")

# Convert date column to datetime
date["date"] = pd.to_datetime(date["date"])

# Get today's date and time
today = datetime.datetime.today()

print("Current date and time:", today)

# Calculate time elapsed
date["time_elapsed"] = today - date["date"]

# Extract elapsed days
date["days_passed"] = date["time_elapsed"].dt.days

# Calculate elapsed months
date["months_passed"] = np.round(
    (today - date["date"]) / np.timedelta64(1, "M"),
    0
)

# Display results
print("\nElapsed time:")
print(date[["date", "time_elapsed", "days_passed", "months_passed"]].head())
