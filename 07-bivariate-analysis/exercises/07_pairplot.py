
import seaborn as sns
import matplotlib.pyplot as plt

# Load Iris dataset
iris = sns.load_dataset("iris")

# Display first five rows
print(iris.head())

# Create pairplot
sns.pairplot(
    iris,
    hue="species"
)

# Display plot
plt.show()
