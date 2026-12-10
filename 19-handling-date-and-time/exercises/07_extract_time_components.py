
import pandas as pd

# Load messages dataset
time = pd.read_csv("19-handling-date-and-time/messages.csv")

# Convert date column to datetime
time["date"] = pd.to_datetime(time["date"])

# Extract hour, minute and second
time["hour"] = time["date"].dt.hour
time["min"] = time["date"].dt.minute
time["sec"] = time["date"].dt.second

print("Extracted time components:")
print(time.head())

# Extract complete time
time["time"] = time["date"].dt.time

print("\nComplete time extracted:")
print(time[["date", "time"]].head())

