
import seaborn as sns
import matplotlib.pyplot as plt

# Load Flights dataset
flights = sns.load_dataset("flights")

# Display first five rows
print(flights.head())

# Create lineplot
sns.lineplot(
    data=flights,
    x="year",
    y="passengers"
)

# Add title and labels
plt.title("Number of Passengers Over the Years")
plt.xlabel("Year")
plt.ylabel("Number of Passengers")

# Display plot
plt.show()
