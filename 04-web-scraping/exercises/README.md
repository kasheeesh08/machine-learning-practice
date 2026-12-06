
# Day 18 - Web Scraping using Python

This folder contains practical implementations from Day 18 of the CampusX 100 Days of Machine Learning course.

## Topics Covered

- Fetching webpages using Requests.
- Understanding HTTP response status codes.
- Parsing HTML using BeautifulSoup.
- Finding HTML elements using tags and CSS classes.
- Extracting company information from webpages.
- Converting scraped information into Pandas DataFrames.
- Scraping multiple pages.
- Combining multiple DataFrames using `pd.concat()`.

## Folder Structure

```text
04-web-scraping/
│
├── exercises/
│   ├── 01_fetch_webpage.py
│   ├── 02_parse_html.py
│   ├── 03_extract_company_details.py
│   ├── 04_create_dataframe.py
│   └── 05_scrape_multiple_pages.py
│
└── README.md
```

## Exercises

| File | Description |
|---|---|
| `01_fetch_webpage.py` | Fetch a webpage using Requests |
| `02_parse_html.py` | Parse HTML using BeautifulSoup |
| `03_extract_company_details.py` | Extract company names |
| `04_create_dataframe.py` | Extract company information into a DataFrame |
| `05_scrape_multiple_pages.py` | Scrape multiple pages and combine results |

## Technologies Used

- Python
- Pandas
- NumPy
- Requests
- BeautifulSoup
- lxml

## Installation

Install the required libraries:

```bash
pip install pandas numpy requests beautifulsoup4 lxml
```

## Running the Exercises

Run individual exercises from the repository root:

```bash
python 04-web-scraping/exercises/01_fetch_webpage.py
```

Replace the filename to execute other exercises.

## Important Notes

- The practical uses AmbitionBox as its example website.
- Website HTML structures can change over time.
- Automated requests may receive HTTP 403 or 429 responses.
- The multi-page implementation starts with five pages for testing.
- Respect website access restrictions and applicable terms.

---

Part of my hands-on implementation of the CampusX 100 Days of Machine Learning course.
