
import requests
from bs4 import BeautifulSoup

# Fetch the webpage
url = "https://www.ambitionbox.com/list-of-companies?page=1"

headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 6.3; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/80.0.3987.162 Safari/537.36"
}

webpage = requests.get(url, headers=headers)

print("Status Code:", webpage.status_code)

# Parse the HTML
soup = BeautifulSoup(webpage.text, "lxml")

# Extract company names
print("\nCompany Names:\n")

for company in soup.find_all("h2"):
    print(company.text.strip())
