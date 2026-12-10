
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import KBinsDiscretizer
from sklearn.compose import ColumnTransformer
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import cross_val_score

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


def discretize(bins, strategy):

    kbin_age = KBinsDiscretizer(
        n_bins=bins, encode="ordinal", strategy=strategy
    )

    kbin_fare = KBinsDiscretizer(
        n_bins=bins, encode="ordinal", strategy=strategy
    )

    trf = ColumnTransformer([
        ("first", kbin_age, [0]),
        ("second", kbin_fare, [1])
    ])

    X_trf = trf.fit_transform(X)

    # Evaluate Decision Tree using binned features
    scores = cross_val_score(
        DecisionTreeClassifier(),
        X_trf,
        y,
        cv=10,
        scoring="accuracy"
    )

    print("Mean Cross-validation Accuracy:", np.mean(scores))

    # Compare Age before and after binning
    plt.figure(figsize=(14, 4))

    plt.subplot(121)
    plt.hist(X["Age"])
    plt.title("Age Before Binning")

    plt.subplot(122)
    plt.hist(X_trf[:, 0], color="red")
    plt.title("Age After Binning")

    plt.show()

    # Compare Fare before and after binning
    plt.figure(figsize=(14, 4))

    plt.subplot(121)
    plt.hist(X["Fare"])
    plt.title("Fare Before Binning")

    plt.subplot(122)
    plt.hist(X_trf[:, 1], color="red")
    plt.title("Fare After Binning")

    plt.show()


# Experiment with 5 bins and K-Means strategy
discretize(5, "kmeans")
