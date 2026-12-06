
import requests
import os
import pandas as pd
import time
from dotenv import load_dotenv

# Load API credentials
load_dotenv()
api_key = os.getenv("TMDB_API_KEY")

# API endpoint
url = "https://api.themoviedb.org/3/movie/top_rated"

# Store all movie records
all_movies = []

# Fetch data from 428 pages
for page in range(1, 429):

    params = {
        "api_key": api_key,
        "language": "en-US",
        "page": page
    }

    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()

    data = response.json()

    # Add current page records
    all_movies.extend(data["results"])

    print(f"Fetched page {page}/428")

    # Small delay between requests
    time.sleep(0.25)

# Create DataFrame
df = pd.DataFrame(all_movies)

# Select required columns
df = df[
    [
        "id",
        "title",
        "overview",
        "release_date",
        "popularity",
        "vote_average",
        "vote_count"
    ]
]

# Display results
print("\nFinal DataFrame:")
print(df.head())

print("\nShape:", df.shape)
print("\nTotal movies fetched:", len(df))

# Save the DataFrame as CSV
output_path = os.path.join(
    os.path.dirname(__file__),
    "data",
    "movies.csv"
)

df.to_csv(output_path, index=False)

print("\nDataset saved successfully!")
print("File location:", output_path)