
import pandas as pd

# Load orders dataset
date = pd.read_csv("19-handling-date-and-time/orders.csv")

# Convert date column to datetime
date["date"] = pd.to_datetime(date["date"])

# Extract month number
date["date_month_no"] = date["date"].dt.month

print("Month number:")
print(date[["date", "date_month_no"]].head())

# Extract month name
date["date_month_name"] = date["date"].dt.month_name()

print("\nMonth name:")
print(date[["date", "date_month_no", "date_month_name"]].head())
