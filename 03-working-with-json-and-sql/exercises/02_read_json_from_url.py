
import pandas as pd

# API URL providing exchange rates relative to INR
url = "https://api.exchangerate-api.com/v4/latest/INR"

# Read JSON data directly from the URL
df = pd.read_json(url)

# Display the data
print(df)

print("\nDataset shape:", df.shape)
print("\nColumns:", df.columns.tolist())
