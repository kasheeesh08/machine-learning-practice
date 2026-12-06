
# Fetch Movies from TMDB API

## Objective
Fetch movie data from The Movie Database (TMDB) API and convert the JSON response into a Pandas DataFrame.

## Technologies Used
- Python 3.11
- Requests
- Pandas
- Python-dotenv
- TMDB API

## Implementation
1. Connect to the TMDB API using an API key.
2. Send GET requests to fetch popular movies.
3. Retrieve data from multiple API pages.
4. Extract movie records from JSON responses.
5. Convert the records into a Pandas DataFrame.
6. Export the dataset into a CSV file.

## Dataset Details
- Source: TMDB API
- API endpoint: `/3/movie/popular`
- Pages fetched: 5
- Records fetched: 100
- Features: 15

## Output
The fetched dataset is saved as:

`data/popular_movies.csv`

## Execution

Run from the repository root:

```bash
python 01-data-acquisition/fetch-movies-from-api/main.py
```

## Security
API credentials are stored in a local `.env` file and excluded from version control.
