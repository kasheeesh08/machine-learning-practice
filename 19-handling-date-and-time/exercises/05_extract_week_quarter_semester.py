
import numpy as np
import pandas as pd

# Load orders dataset
date = pd.read_csv("19-handling-date-and-time/orders.csv")

# Convert date column to datetime
date["date"] = pd.to_datetime(date["date"])

# Extract week of the year
# isocalendar().week is used instead of the removed dt.week property
date["date_week"] = date["date"].dt.isocalendar().week

# Extract quarter
date["quarter"] = date["date"].dt.quarter

# Extract semester
date["semester"] = np.where(
    date["quarter"].isin([1, 2]),
    1,
    2
)

# Display results
print(date[
    ["date", "date_week", "quarter", "semester"]
].head(10))
