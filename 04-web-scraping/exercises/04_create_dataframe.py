
import pandas as pd
import requests
from bs4 import BeautifulSoup

# Fetch webpage
url = "https://www.ambitionbox.com/list-of-companies?page=1"

headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 6.3; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/80.0.3987.162 Safari/537.36"
}

response = requests.get(url, headers=headers)
print("Status Code:", response.status_code)
response.raise_for_status()

# Parse HTML
soup = BeautifulSoup(response.text, "lxml")

# Find company containers
companies = soup.find_all(
    "div",
    class_="company-content-wrapper"
)

print("Companies found:", len(companies))

# Create lists for extracted information
name = []
rating = []
reviews = []
company_type = []
headquarters = []
company_age = []
no_of_employees = []

# Extract information from each company
for company in companies:
    name.append(company.find("h2").text.strip())
    rating.append(company.find("p", class_="rating").text.strip())
    reviews.append(company.find("a", class_="review-count").text.strip())

    info = company.find_all("p", class_="infoEntity")

    company_type.append(info[0].text.strip())
    headquarters.append(info[1].text.strip())
    company_age.append(info[2].text.strip())
    no_of_employees.append(info[3].text.strip())

# Create DataFrame
df = pd.DataFrame({
    "name": name,
    "rating": rating,
    "reviews": reviews,
    "company_type": company_type,
    "Head_Quarters": headquarters,
    "Company_Age": company_age,
    "No_of_Employee": no_of_employees
})

print("\nExtracted company information:")
print(df.head())

print("\nDataFrame shape:", df.shape)
