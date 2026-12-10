
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import KBinsDiscretizer
from sklearn.compose import ColumnTransformer
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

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

# Create quantile-based discretizers
kbin_age = KBinsDiscretizer(
    n_bins=15, encode="ordinal", strategy="quantile"
)

kbin_fare = KBinsDiscretizer(
    n_bins=15, encode="ordinal", strategy="quantile"
)

# Apply binning
trf = ColumnTransformer([
    ("first", kbin_age, [0]),
    ("second", kbin_fare, [1])
])

X_train_trf = trf.fit_transform(X_train)
X_test_trf = trf.transform(X_test)

# Train Decision Tree on binned features
clf = DecisionTreeClassifier()
clf.fit(X_train_trf, y_train)

# Make predictions
y_pred = clf.predict(X_test_trf)

# Evaluate model
print("Accuracy using binned features:")
print(accuracy_score(y_test, y_pred))
