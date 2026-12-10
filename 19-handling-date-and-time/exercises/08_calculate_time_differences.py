
import datetime
import numpy as np
import pandas as pd

# Load messages dataset
time = pd.read_csv("19-handling-date-and-time/messages.csv")

# Convert date column to datetime
time["date"] = pd.to_datetime(time["date"])

# Get current date and time
today = datetime.datetime.today()

print("Current date and time:", today)

# Calculate time difference
time_difference = today - time["date"]

# Calculate difference in seconds
time["seconds_passed"] = (
    time_difference / np.timedelta64(1, "s")
)

# Calculate difference in minutes
time["minutes_passed"] = (
    time_difference / np.timedelta64(1, "m")
)

# Calculate difference in hours
time["hours_passed"] = (
    time_difference / np.timedelta64(1, "h")
)

# Display results
print("\nTime differences:")
print(time[
    ["date", "seconds_passed", "minutes_passed", "hours_passed"]
].head())
