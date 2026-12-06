
import requests
import os
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("TMDB_API_KEY")

url = "https://api.themoviedb.org/3/movie/popular"

# Store all movie records
movies = []

# Fetch first 5 pages
for page in range(1, 6):

    params = {
        "api_key": api_key,
        "language": "en-US",
        "page": page
    }

    response = requests.get(url, params=params)
    response.raise_for_status()

    data = response.json()

    # Add movies from current page
    movies.extend(data["results"])

    print(f"Fetched page {page}")

# Convert all movies into DataFrame
df = pd.DataFrame(movies)

print("\nDataFrame:")
print(df.head())

print("\nShape:", df.shape)


# Display dataset dimensions
print("\nDataFrame Shape:", df.shape)

# Create directory for storing datasets
import os
os.makedirs(
    "01-data-acquisition/fetch-movies-from-api/data",
    exist_ok=True
)

# Save DataFrame as CSV
df.to_csv(
    "01-data-acquisition/fetch-movies-from-api/data/popular_movies.csv",
    index=False
)

print("\nDataset saved successfully!")
