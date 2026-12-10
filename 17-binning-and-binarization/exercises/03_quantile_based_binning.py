
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import KBinsDiscretizer
from sklearn.compose import ColumnTransformer

# Load dataset
df = pd.read_csv(
    "17-binning-and-binarization/train.csv",
    usecols=["Age", "Fare", "Survived"]
)

# Remove missing values
df.dropna(inplace=True)

# Separate features and target
X = df.iloc[:, 1:]
y = df.iloc[:, 0]

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create discretizers for Age and Fare
kbin_age = KBinsDiscretizer(
    n_bins=15, encode="ordinal", strategy="quantile"
)

kbin_fare = KBinsDiscretizer(
    n_bins=15, encode="ordinal", strategy="quantile"
)

# Apply binning using ColumnTransformer
trf = ColumnTransformer([
    ("first", kbin_age, [0]),
    ("second", kbin_fare, [1])
])

X_train_trf = trf.fit_transform(X_train)
X_test_trf = trf.transform(X_test)

# Display bin boundaries
print("Age bin edges:")
print(trf.named_transformers_["first"].bin_edges_)

print("\nFare bin edges:")
print(trf.named_transformers_["second"].bin_edges_)

# Compare original and transformed values
output = pd.DataFrame({
    "age": X_train["Age"],
    "age_trf": X_train_trf[:, 0],
    "fare": X_train["Fare"],
    "fare_trf": X_train_trf[:, 1]
})

# Display corresponding bin intervals
output["age_labels"] = pd.cut(
    X_train["Age"],
    bins=trf.named_transformers_["first"].bin_edges_[0].tolist()
)

output["fare_labels"] = pd.cut(
    X_train["Fare"],
    bins=trf.named_transformers_["second"].bin_edges_[0].tolist()
)

print("\nOriginal and transformed values:")
print(output.sample(5))
