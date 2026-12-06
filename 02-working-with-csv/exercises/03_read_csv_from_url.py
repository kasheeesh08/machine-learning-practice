
import pandas as pd
import requests
from io import StringIO

# CSV file hosted online
url = "https://raw.githubusercontent.com/cs109/2014_data/master/countries.csv"

headers = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10.14; rv:66.0) Gecko/20100101 Firefox/66.0"
}

# Send GET request
req = requests.get(url, headers=headers)
req.raise_for_status()

# Convert response text into a file-like object
data = StringIO(req.text)

# Read CSV into DataFrame
df = pd.read_csv(data)

print(df.head())
print("\nDataset shape:", df.shape)
print("\nColumns:", df.columns.tolist())
