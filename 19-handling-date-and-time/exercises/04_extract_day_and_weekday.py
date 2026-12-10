
import numpy as np
import pandas as pd

# Load orders dataset
date = pd.read_csv("19-handling-date-and-time/orders.csv")

# Convert date column to datetime
date["date"] = pd.to_datetime(date["date"])

# Extract day of the month
date["date_day"] = date["date"].dt.day

# Extract day of the week as a number
date["date_dow"] = date["date"].dt.dayofweek

# Extract day name
date["date_dow_name"] = date["date"].dt.day_name()

# Identify weekends
date["date_is_weekend"] = np.where(
    date["date_dow_name"].isin(["Sunday", "Saturday"]),
    1,
    0
)

# Display results
print(date[
    ["date", "date_day", "date_dow",
     "date_dow_name", "date_is_weekend"]
].head(10))
