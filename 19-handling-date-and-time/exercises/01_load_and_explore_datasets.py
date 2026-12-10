
import pandas as pd

# Load both datasets
date = pd.read_csv("19-handling-date-and-time/orders.csv")
time = pd.read_csv("19-handling-date-and-time/messages.csv")

# Explore orders dataset
print("ORDERS DATASET")
print("\nFirst five rows:")
print(date.head())

print("\nDataset information:")
date.info()

# Explore messages dataset
print("\n\nMESSAGES DATASET")
print("\nFirst five rows:")
print(time.head())

print("\nDataset information:")
time.info()
