
import requests

# URL of the AmbitionBox company listing page
url = "https://www.ambitionbox.com/list-of-companies?page=1"

# Send an HTTP request
webpage = requests.get(url)

# Display response details
print("Status Code:", webpage.status_code)
print("\nResponse URL:", webpage.url)

print("\nFirst 500 characters of webpage:")
print(webpage.text[:500])
