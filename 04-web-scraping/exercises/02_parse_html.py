
import requests
from bs4 import BeautifulSoup

# Fetch the webpage
url = "https://www.ambitionbox.com/list-of-companies?page=1"
webpage = requests.get(url)

# Check the response
print("Status Code:", webpage.status_code)

# Parse HTML using BeautifulSoup
soup = BeautifulSoup(webpage.text, "lxml")

# Display the page heading
print("\nPage Heading:")
print(soup.find_all("h1")[0].text.strip())

# Display formatted HTML
print("\nFirst 1000 characters of formatted HTML:")
print(soup.prettify()[:1000])
