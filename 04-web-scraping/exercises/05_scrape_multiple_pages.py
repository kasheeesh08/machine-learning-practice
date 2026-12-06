
import pandas as pd
import numpy as np
import requests
import time
from bs4 import BeautifulSoup

BASE_URL = "https://www.ambitionbox.com/list-of-companies?page={}"

headers = {
    "User-Agent": "Mozilla/5.0"
}

all_pages = []

# Start with 5 pages for testing
for page in range(1, 6):
    print(f"Scraping page {page}...")

    response = requests.get(
        BASE_URL.format(page),
        headers=headers,
        timeout=20
    )

    if response.status_code in (403, 429):
        print(f"Access restricted on page {page}. Stopping.")
        break

    response.raise_for_status()

    soup = BeautifulSoup(response.text, "lxml")

    companies = soup.find_all(
        "div",
        class_="company-content-wrapper"
    )

    if not companies:
        print("No company records found. Stopping.")
        break

    page_data = []

    for company in companies:
        info = company.find_all("p", class_="infoEntity")

        try:
            name = company.find("h2").text.strip()
        except (AttributeError, IndexError):
            name = np.nan

        try:
            rating = company.find("p", class_="rating").text.strip()
        except (AttributeError, IndexError):
            rating = np.nan

        try:
            reviews = company.find("a", class_="review-count").text.strip()
        except (AttributeError, IndexError):
            reviews = np.nan

        details = []
        for index in range(4):
            try:
                details.append(info[index].text.strip())
            except IndexError:
                details.append(np.nan)

        page_data.append({
            "name": name,
            "rating": rating,
            "reviews": reviews,
            "company_type": details[0],
            "Head_Quarters": details[1],
            "Company_Age": details[2],
            "No_of_Employee": details[3]
        })

    page_df = pd.DataFrame(page_data)
    all_pages.append(page_df)

    time.sleep(1)

# Combine all scraped pages
if all_pages:
    final = pd.concat(all_pages, ignore_index=True)

    print("\nFinal DataFrame:")
    print(final.head())

    print("\nFinal DataFrame shape:", final.shape)
else:
    print("No data was scraped.")
