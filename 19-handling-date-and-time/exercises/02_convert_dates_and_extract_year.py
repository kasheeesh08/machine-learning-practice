
import pandas as pd

# Load orders dataset
date = pd.read_csv("19-handling-date-and-time/orders.csv")

# Convert date column to datetime
date["date"] = pd.to_datetime(date["date"])

# Extract year
date["date_year"] = date["date"].dt.year

# Display results
print("Original date and extracted year:")
print(date[["date", "date_year"]].sample(5))

# Check updated data types
print("\nUpdated dataset information:")
date.info()
